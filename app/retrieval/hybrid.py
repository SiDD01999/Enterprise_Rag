"""
app/retrieval/hybrid.py
=======================
Enterprise System Design: Hybrid Search with Reciprocal Rank Fusion (RRF)

WHY THIS FILE EXISTS:
  Vector search (semantic) and BM25 (exact lexical) produce scores on completely
  incompatible scales (cosine [0,1] vs BM25 [0, inf)).
  RRF merges both ranked lists using ONLY rank positions:
      RRF(d) = 1 / (k + rank_vector(d)) + 1 / (k + rank_keyword(d))
  with standard constant k = 60.

DESIGN NOTE ON ASYNC SESSION SAFETY:
  SQLAlchemy's AsyncSession is NOT safe for concurrent queries on the same session
  via asyncio.gather(). We await vector_search and keyword_search sequentially on
  the shared request session (fast, deterministic, zero session-state corruption).
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.embedder import BaseEmbedder
from app.observability.tracer import RequestTrace
from app.retrieval.keyword_search import keyword_search
from app.retrieval.vector_search import ScoredChunk, vector_search


@dataclass
class HybridChunkResult:
    """Fused retrieval result carrying provenance and per-retriever ranks."""
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    text: str
    rrf_score: float
    vector_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


def reciprocal_rank_fusion(
    vector_results: List[ScoredChunk],
    keyword_results: List[ScoredChunk],
    k: int = 60,
    top_k: int = 5,
) -> List[HybridChunkResult]:
    """
    Merges vector and keyword ranked lists using Reciprocal Rank Fusion (RRF).

    Chunks appearing near the top of BOTH lists receive contributions from both
    terms and naturally rise above chunks that only score well in one retriever.
    """
    fused: Dict[str, HybridChunkResult] = {}

    for rank, item in enumerate(vector_results, start=1):
        entry = fused.get(item.chunk_id)
        if entry is None:
            entry = HybridChunkResult(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_title=item.document_title,
                chunk_index=item.chunk_index,
                text=item.text,
                rrf_score=0.0,
            )
            fused[item.chunk_id] = entry
        entry.vector_rank = rank
        entry.rrf_score += 1.0 / (k + rank)

    for rank, item in enumerate(keyword_results, start=1):
        entry = fused.get(item.chunk_id)
        if entry is None:
            entry = HybridChunkResult(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_title=item.document_title,
                chunk_index=item.chunk_index,
                text=item.text,
                rrf_score=0.0,
            )
            fused[item.chunk_id] = entry
        entry.keyword_rank = rank
        entry.rrf_score += 1.0 / (k + rank)

    ranked = sorted(fused.values(), key=lambda r: r.rrf_score, reverse=True)
    return ranked[:top_k]


async def hybrid_search(
    db: AsyncSession,
    embedder: BaseEmbedder,
    tenant_id: str,
    query: str,
    top_k: int = 5,
    candidate_k: int = 20,
    document_id: Optional[str] = None,
    allowed_access_levels: Optional[Sequence[str]] = None,
    trace: Optional[RequestTrace] = None,
) -> List[HybridChunkResult]:
    """
    Executes end-to-end hybrid retrieval for a tenant:
      1. Embed query once with the active embedder
      2. Run tenant-scoped & RBAC-scoped vector similarity search (candidate_k)
      3. Run tenant-scoped & RBAC-scoped BM25 keyword search (candidate_k)
      4. Fuse both lists via RRF (k=60) and return top_k
    """
    def _span(name: str):
        return trace.span(name) if trace is not None else nullcontext()

    with _span("retrieval.embed"):
        query_embedding = await embedder.embed(query)

    with _span("retrieval.vector"):
        vec_results = await vector_search(
            db=db,
            tenant_id=tenant_id,
            query_embedding=query_embedding,
            top_k=candidate_k,
            document_id=document_id,
            allowed_access_levels=allowed_access_levels,
        )

    with _span("retrieval.bm25"):
        kw_results = await keyword_search(
            db=db,
            tenant_id=tenant_id,
            query=query,
            top_k=candidate_k,
            document_id=document_id,
            allowed_access_levels=allowed_access_levels,
        )

    return reciprocal_rank_fusion(
        vector_results=vec_results,
        keyword_results=kw_results,
        k=60,
        top_k=top_k,
    )
