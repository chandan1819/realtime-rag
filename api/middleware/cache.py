"""
Redis caching middleware for FastAPI.

Caches GET and POST /query responses by (method, path, body_hash).
Cache-Control headers drive TTL.
"""
import hashlib
import json
import logging

import redis.asyncio as aioredis
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

CACHEABLE_PATHS = {"/query"}
CACHE_TTL = settings.redis_cache_ttl


class CacheMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, **kwargs):
        super().__init__(app, **kwargs)
        self._redis: aioredis.Redis = aioredis.from_url(
            settings.redis_url, encoding="utf-8", decode_responses=True
        )

    async def dispatch(self, request: Request, call_next):
        # Only cache exact /query POST (not /query/stream or WS)
        if request.method != "POST" or request.url.path not in CACHEABLE_PATHS:
            return await call_next(request)

        # Read body and restore it for downstream handlers
        body = await request.body()
        cache_key = self._make_key(request.url.path, body)

        cached = await self._redis.get(cache_key)
        if cached:
            logger.debug("Cache HIT: %s", cache_key)
            data = json.loads(cached)
            return Response(
                content=json.dumps(data),
                media_type="application/json",
                headers={"X-Cache": "HIT"},
            )

        # Patch the request body so downstream can re-read it
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        request._receive = receive
        response = await call_next(request)

        # Cache 200 responses
        if response.status_code == 200:
            resp_body = b""
            async for chunk in response.body_iterator:
                resp_body += chunk
            await self._redis.setex(cache_key, CACHE_TTL, resp_body.decode())
            logger.debug("Cache SET: %s (TTL=%ds)", cache_key, CACHE_TTL)
            return Response(
                content=resp_body,
                status_code=response.status_code,
                headers={**dict(response.headers), "X-Cache": "MISS"},
                media_type=response.media_type,
            )

        return response

    @staticmethod
    def _make_key(path: str, body: bytes) -> str:
        digest = hashlib.sha256(body).hexdigest()[:16]
        return f"rag:cache:{path}:{digest}"
