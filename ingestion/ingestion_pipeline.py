"""
Data Ingestion Layer
Supports: PDFs, DOCX, web pages, APIs, databases
Modes:    Streaming (Kafka) + Batch
Includes: cleaning, deduplication, metadata tagging
"""
import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, AsyncGenerator, Iterator
from urllib.parse import urlparse

import aiohttp
try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

try:
    from aiokafka import AIOKafkaConsumer, AIOKafkaProducer  # type: ignore
    HAS_KAFKA = True
except ImportError:
    HAS_KAFKA = False

from bs4 import BeautifulSoup
try:
    from docx import Document as DocxDocument  # type: ignore
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class SourceType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    WEB = "web"
    API = "api"
    DATABASE = "database"
    TEXT = "text"


@dataclass
class RawDocument:
    content: str
    source: str
    source_type: SourceType
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = ""
    ingested_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = self._compute_hash()

    def _compute_hash(self) -> str:
        """Content-addressable ID — deduplication key."""
        payload = f"{self.source}:{self.content[:256]}"
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "source": self.source,
            "source_type": self.source_type.value,
            "metadata": self.metadata,
            "ingested_at": self.ingested_at,
        }


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------

class PDFExtractor:
    """Extract text + metadata from PDFs via PyMuPDF."""

    def extract(self, path: str | Path) -> RawDocument:
        path = Path(path)
        doc = fitz.open(str(path))
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text")
            pages.append(text)

        metadata = doc.metadata or {}
        metadata["page_count"] = doc.page_count
        metadata["file_name"] = path.name

        return RawDocument(
            content="\n\n".join(pages),
            source=str(path),
            source_type=SourceType.PDF,
            metadata=metadata,
        )


class DocxExtractor:
    def extract(self, path: str | Path) -> RawDocument:
        path = Path(path)
        doc = DocxDocument(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return RawDocument(
            content="\n\n".join(paragraphs),
            source=str(path),
            source_type=SourceType.DOCX,
            metadata={"file_name": path.name},
        )


class WebExtractor:
    """Async web page scraper with main-content extraction."""

    async def extract(self, url: str, session: aiohttp.ClientSession) -> RawDocument:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            resp.raise_for_status()
            html = await resp.text()

        soup = BeautifulSoup(html, "html.parser")

        # Remove noise
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        # Prefer <article> / <main> if present
        main = soup.find("article") or soup.find("main") or soup.body
        text = main.get_text(separator="\n", strip=True) if main else ""

        domain = urlparse(url).netloc
        return RawDocument(
            content=text,
            source=url,
            source_type=SourceType.WEB,
            metadata={"domain": domain, "title": soup.title.string if soup.title else ""},
        )


# ---------------------------------------------------------------------------
# Cleaning & Deduplication
# ---------------------------------------------------------------------------

class DataCleaner:
    """Normalize whitespace, remove control chars, truncate giant docs."""

    MAX_CHARS = 500_000  # ~125k tokens

    def clean(self, doc: RawDocument) -> RawDocument:
        import re
        text = doc.content
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)  # ctrl chars
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = text.strip()
        if len(text) > self.MAX_CHARS:
            logger.warning("Document %s truncated (%d chars)", doc.doc_id, len(text))
            text = text[: self.MAX_CHARS]
        doc.content = text
        return doc


class DeduplicationFilter:
    """Bloom-filter-style in-memory deduplication; swap for Redis SET in prod."""

    def __init__(self):
        self._seen: set[str] = set()

    def is_duplicate(self, doc: RawDocument) -> bool:
        if doc.doc_id in self._seen:
            return True
        self._seen.add(doc.doc_id)
        return False

    def mark_seen(self, doc_id: str):
        self._seen.add(doc_id)


# ---------------------------------------------------------------------------
# Metadata Tagger
# ---------------------------------------------------------------------------

class MetadataTagger:
    """Enrich documents with computed metadata fields."""

    def tag(self, doc: RawDocument) -> RawDocument:
        doc.metadata.update(
            {
                "char_count": len(doc.content),
                "word_count": len(doc.content.split()),
                "language": self._detect_language(doc.content),
                "version": "1.0",
            }
        )
        return doc

    @staticmethod
    def _detect_language(text: str) -> str:
        # Fast heuristic; replace with langdetect for production
        try:
            from langdetect import detect  # type: ignore
            return detect(text[:2000])
        except Exception:
            return "en"


# ---------------------------------------------------------------------------
# Streaming Ingestion (Kafka — optional, skipped in local mode)
# ---------------------------------------------------------------------------

class InMemoryQueue:
    """Fallback queue used when Kafka is not available (local dev)."""

    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue()

    async def publish(self, doc: RawDocument):
        await self._queue.put(doc)

    async def consume(self) -> AsyncGenerator[RawDocument, None]:
        while True:
            doc = await self._queue.get()
            yield doc


class KafkaIngestionProducer:
    """Publish raw documents to Kafka topic (no-op when Kafka unavailable)."""

    def __init__(self):
        self._producer = None
        self._fallback = InMemoryQueue()

    async def start(self):
        if not HAS_KAFKA:
            logger.info("Kafka not available — using in-memory queue")
            return
        self._producer = AIOKafkaProducer(  # type: ignore[name-defined]
            bootstrap_servers=settings.kafka_bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode(),
        )
        try:
            await self._producer.start()
        except Exception as exc:
            logger.warning("Kafka start failed (%s) — falling back to in-memory queue", exc)
            self._producer = None

    async def stop(self):
        if self._producer:
            await self._producer.stop()

    async def publish(self, doc: RawDocument):
        if self._producer:
            await self._producer.send_and_wait(
                settings.kafka_ingestion_topic,
                value=doc.to_dict(),
                key=doc.doc_id.encode(),
            )
            logger.debug("Published doc %s to Kafka", doc.doc_id)
        else:
            await self._fallback.publish(doc)
            logger.debug("Queued doc %s in-memory", doc.doc_id)


# ---------------------------------------------------------------------------
# Orchestrating Pipeline
# ---------------------------------------------------------------------------

class IngestionPipeline:
    """
    High-level facade that wires together extractors → cleaner →
    deduplication → tagger → Kafka producer.
    """

    def __init__(self):
        self.cleaner = DataCleaner()
        self.dedup = DeduplicationFilter()
        self.tagger = MetadataTagger()
        self.producer = KafkaIngestionProducer()
        self._pdf = PDFExtractor()
        self._docx = DocxExtractor()
        self._web = WebExtractor()

    async def start(self):
        await self.producer.start()

    async def stop(self):
        await self.producer.stop()

    async def ingest_file(self, path: str | Path) -> RawDocument | None:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            if not HAS_FITZ:
                raise ImportError("PyMuPDF not installed. pip install PyMuPDF")
            doc = self._pdf.extract(path)
        elif suffix in (".docx", ".doc"):
            if not HAS_DOCX:
                raise ImportError("python-docx not installed. pip install python-docx")
            doc = self._docx.extract(path)
        else:
            doc = RawDocument(
                content=path.read_text(errors="ignore"),
                source=str(path),
                source_type=SourceType.TEXT,
                metadata={"file_name": path.name},
            )
        return await self._process(doc)

    async def ingest_url(self, url: str, session: aiohttp.ClientSession) -> RawDocument | None:
        doc = await self._web.extract(url, session)
        return await self._process(doc)

    async def ingest_batch(self, paths: list[str | Path]) -> list[RawDocument]:
        results = []
        tasks = [self.ingest_file(p) for p in paths]
        for coro in asyncio.as_completed(tasks):
            doc = await coro
            if doc:
                results.append(doc)
        return results

    async def _process(self, doc: RawDocument) -> RawDocument | None:
        doc = self.cleaner.clean(doc)
        if self.dedup.is_duplicate(doc):
            logger.info("Skipping duplicate doc %s", doc.doc_id)
            return None
        doc = self.tagger.tag(doc)
        await self.producer.publish(doc)
        logger.info("Ingested doc %s (%d words)", doc.doc_id, doc.metadata["word_count"])
        return doc

    def batch_iter_directory(self, directory: str | Path) -> Iterator[Path]:
        """Yield all supported files from a directory tree."""
        root = Path(directory)
        for pattern in ("**/*.pdf", "**/*.docx", "**/*.txt", "**/*.md"):
            yield from root.glob(pattern)
