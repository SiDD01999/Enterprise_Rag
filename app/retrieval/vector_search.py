"""
app/retrieval/vector_search.py
==============================
Enterprise System Design: Tenant-Isolated Vector Similarity Search

WHY THIS FILE EXISTS:
  Finds document chunks that are semantically similar to the user's query
  using cosine similarity between the query embedding and stored chunk embeddings.

DESIGN CHOICE — Tenant Filtering BEFORE Ranking:
  Every SQL query filters `WHERE tenant_id = :tenant_id` BEFORE computing
  similarity or applying top-k limits.
  Never post-filter after top-k — otherwise Tenant B's chunks could fill up
  the top-k slots and hide Tenant A's relevant results (or leak data).

PRODUCTION UPGRADE PATH (pgvector):
  In PostgreSQL with pgvector, this module swaps the Python cosine loop for:
    ORDER BY embedding <=> :query_vec LIMIT :top_k
  backed by an HNSW index — without changing hybrid.py or router.py.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk


@dataclass
class ScoredChunk:
    """A retrieved chunk with its similarity/relevance score and provenance."""
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    text: str
    score: float
    start_char: int = 0
    end_char: int = 0


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Computes cosine similarity in [-1.0, 1.0] between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


async def vector_search(
    db: AsyncSession,
    tenant_id: str,
    query_embedding: List[float],
    top_k: int = 10,
    document_id: Optional[str] = None,
    allowed_access_levels: Optional[Sequence[str]] = None,
) -> List[ScoredChunk]:
    """
    Retrieves top_k most semantically similar chunks strictly scoped to tenant_id
    and the caller's RBAC allowed_access_levels.
    """
    stmt = (
        select(DocumentChunk, Document.title)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(DocumentChunk.tenant_id == tenant_id)
    )
    if allowed_access_levels is not None:
        stmt = stmt.where(DocumentChunk.access_level.in_(allowed_access_levels))
    if document_id:
        stmt = stmt.where(DocumentChunk.document_id == document_id)

    result = await db.execute(stmt)
    rows = result.all()

    scored: List[ScoredChunk] = []
    for chunk, doc_title in rows:
        if not chunk.embedding:
            continue
        sim = cosine_similarity(query_embedding, chunk.embedding)
        scored.append(
            ScoredChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_title=doc_title,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=sim,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]
