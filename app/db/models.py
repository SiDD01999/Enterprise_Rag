import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base SQLAlchemy declarative class."""
    pass


class Conversation(Base):
    """Represents a multi-turn chat session scoped strictly to a tenant."""
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    tenant_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), default="New Conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    messages: Mapped[List["Message"]] = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )


class Message(Base):
    """Represents a single turn (user or assistant) inside a conversation."""
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # 'user' | 'assistant' | 'system'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")


# =============================================================================
# Stage 6: Ingestion Pipeline — Document + DocumentChunk models
# =============================================================================

class Document(Base):
    """
    Represents an ingested source document scoped to a tenant.

    Design Principle — Separate Document from Chunks:
      Storing document metadata separately from chunks lets us:
      - Delete all chunks for a document and re-ingest (embedding model upgrade)
      - Track ingestion provenance (what file? what time? how many chunks?)
      - List documents per tenant without loading all chunk data

    Why tenant_id here AND on DocumentChunk?
      Redundant but intentional. Querying chunks by document is fast.
      But if we ever query chunks directly (cross-document search), we need
      tenant_id on the chunk itself to prevent cross-tenant leaks.
    """
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    tenant_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    access_level: Mapped[str] = mapped_column(
        String(30), index=True, nullable=False, default="internal"
    )  # 'public' | 'internal' | 'confidential'
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)  # filename or URL
    total_chunks: Mapped[int] = mapped_column(Integer, default=0)
    embedding_model: Mapped[str] = mapped_column(
        String(100), nullable=False, default="mock-embedder-v1"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index",
    )


class DocumentChunk(Base):
    """
    Represents one chunk of a document with its embedding vector.

    Design Principle — Embedding Storage as JSON (Stage 6) vs pgvector (Stage 7):
      pgvector is a PostgreSQL extension that stores vectors natively and enables
      fast approximate nearest-neighbor (ANN) search with IVFFlat / HNSW indexes.

      We store embeddings as JSON arrays now because:
        1. Tests use SQLite (in-memory) which has no pgvector support
        2. We can still verify the full ingestion pipeline works correctly
        3. Stage 7 adds the pgvector column type + migration to real vector storage

      In production: this column becomes VECTOR(768) with an HNSW index.
      The JSON → VECTOR migration is a single Alembic operation.

    Fields:
      chunk_index  → position in document (0-based). Used for ordering and UI display.
      start_char   → offset in original text. Enables source highlighting in UI.
      end_char     → offset in original text. Enables source highlighting in UI.
      embedding    → list of floats (768 for Gemini). JSON for now, VECTOR later.
      embedding_model → which model produced this vector. Critical for version tracking.
    """
    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    tenant_id: Mapped[str] = mapped_column(
        String(100), index=True, nullable=False
    )  # Denormalized for IDOR-safe direct chunk queries
    access_level: Mapped[str] = mapped_column(
        String(30), index=True, nullable=False, default="internal"
    )  # Denormalized for pre-retrieval RBAC filtering in SQL
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, default=0)
    end_char: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[Optional[list]] = mapped_column(
        JSON, nullable=True
    )  # List[float] — becomes VECTOR(768) in Stage 7
    embedding_model: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    document: Mapped["Document"] = relationship("Document", back_populates="chunks")
