"""
Memory & Personalization Layer

Stores:
  - Conversation history per session (Redis)
  - User learning profile (topics seen, difficulty preference)
  - Session-aware retrieval context enrichment
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

import redis.asyncio as aioredis

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class UserProfile:
    user_id: str
    topics_explored: list[str] = field(default_factory=list)
    preferred_depth: str = "intermediate"   # beginner / intermediate / expert
    interaction_count: int = 0
    last_active: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "UserProfile":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Message:
    role: str          # "user" | "assistant"
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class SessionManager:
    """
    Redis-backed session store.

    Keys:
      session:{session_id}:history   → JSON list of messages
      user:{user_id}:profile         → JSON UserProfile
      session:{session_id}:user_id   → string (maps session → user)
    """

    def __init__(self, redis_client: aioredis.Redis | None = None):
        self._redis: aioredis.Redis = redis_client or aioredis.from_url(
            settings.redis_url, encoding="utf-8", decode_responses=True
        )

    # ------------------------------------------------------------------
    # Session History
    # ------------------------------------------------------------------

    async def add_message(self, session_id: str, message: Message):
        key = f"session:{session_id}:history"
        # Get current history
        raw = await self._redis.get(key)
        history: list[dict] = json.loads(raw) if raw else []
        history.append(message.to_dict())
        # Keep last N turns to bound memory
        max_turns = 50
        if len(history) > max_turns:
            history = history[-max_turns:]
        await self._redis.setex(key, settings.session_ttl, json.dumps(history))

    async def get_history(self, session_id: str) -> list[dict]:
        key = f"session:{session_id}:history"
        raw = await self._redis.get(key)
        return json.loads(raw) if raw else []

    async def clear_history(self, session_id: str):
        await self._redis.delete(f"session:{session_id}:history")

    # ------------------------------------------------------------------
    # User Profile
    # ------------------------------------------------------------------

    async def get_profile(self, user_id: str) -> UserProfile:
        key = f"user:{user_id}:profile"
        raw = await self._redis.get(key)
        if raw:
            return UserProfile.from_dict(json.loads(raw))
        return UserProfile(user_id=user_id)

    async def update_profile(self, user_id: str, updates: dict[str, Any]):
        profile = await self.get_profile(user_id)
        for k, v in updates.items():
            if hasattr(profile, k):
                setattr(profile, k, v)
        profile.last_active = datetime.now(timezone.utc).isoformat()
        await self._redis.setex(
            f"user:{user_id}:profile",
            settings.session_ttl * 30,  # 30 days
            json.dumps(profile.to_dict()),
        )

    async def record_interaction(self, user_id: str, topic: str | None = None):
        profile = await self.get_profile(user_id)
        profile.interaction_count += 1
        if topic and topic not in profile.topics_explored:
            profile.topics_explored.append(topic)
            if len(profile.topics_explored) > 100:
                profile.topics_explored = profile.topics_explored[-100:]
        await self.update_profile(user_id, profile.to_dict())

    # ------------------------------------------------------------------
    # Session ↔ User linking
    # ------------------------------------------------------------------

    async def link_session(self, session_id: str, user_id: str):
        await self._redis.setex(
            f"session:{session_id}:user_id",
            settings.session_ttl,
            user_id,
        )

    async def get_user_id(self, session_id: str) -> str | None:
        return await self._redis.get(f"session:{session_id}:user_id")

    # ------------------------------------------------------------------
    # Context enrichment for retrieval
    # ------------------------------------------------------------------

    async def build_retrieval_context(self, session_id: str) -> dict:
        """
        Return metadata that retrieval can use to personalize results:
        - recent topics → boost documents in those domains
        - preferred depth → influence prompt
        """
        user_id = await self.get_user_id(session_id)
        if not user_id:
            return {}
        profile = await self.get_profile(user_id)
        return {
            "preferred_depth": profile.preferred_depth,
            "recent_topics": profile.topics_explored[-5:],
            "interaction_count": profile.interaction_count,
        }
