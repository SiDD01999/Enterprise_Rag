"""
app/retrieval/keyword_search.py
===============================
Enterprise System Design: BM25 Lexical / Keyword Search

WHY THIS FILE EXISTS:
  Dense vector embeddings blur exact identifiers like error codes (`ERR_AUTH_4019`),
  product SKUs, or proper nouns. BM25 catches exact lexical matches and weights
  rare terms much higher than common words.

HOW BM25 WORKS:
  1. Tokenizes query and chunk text into lowercase alphanumeric terms.
  2. IDF (Inverse Document Frequency): rare terms across the tenant's corpus
     get a high weight; common words get a low weight.
  3. TF saturation (k1=1.5): repeating a word 20 times doesn't give 20x the score.
  4. Length normalization (b=0.75): prevents long chunks from unfairly dominating.

PRODUCTION UPGRADE PATH:
  In PostgreSQL at large scale, swap the in-memory loop for a `tsvector` + GIN index
  (`ts_rank_cd`) or Elasticsearch/OpenSearch, keeping the same function signature.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk
from app.retrieval.vector_search import ScoredChunk

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric/underscore tokenizer (preserves codes like ERR_AUTH_4019)."""
    return _TOKEN_PATTERN.findall(text.lower())


def compute_bm25_scores(
    query_tokens: List[str],
    docs_tokens: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    """Computes Okapi BM25 relevance scores for each document against query_tokens."""
    num_docs = len(docs_tokens)
    if num_docs == 0 or not query_tokens:
        return [0.0] * num_docs

    avg_doc_len = sum(len(d) for d in docs_tokens) / num_docs
    if avg_doc_len == 0:
        return [0.0] * num_docs

    # Document frequency for each term across the corpus
    doc_freq: Dict[str, int] = {}
    for tokens in docs_tokens:
        for term in set(tokens):
            doc_freq[term] = doc_freq.get(term, 0) + 1

    scores: List[float] = []
    unique_query_terms = set(query_tokens)

    for tokens in docs_tokens:
        doc_len = len(tokens)
        term_counts = Counter(tokens)
        score = 0.0

        for term in unique_query_terms:
            tf = term_counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freq.get(term, 0)
            # Standard Okapi BM25 IDF with +1 smoothing so rare single-doc corpora stay positive
            idf = math.log(((num_docs - df + 0.5) / (df + 0.5)) + 1.0)
            numerator = tf * (k1 + 1.0)
            denominator = tf + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
            score += idf * (numerator / denominator)

        scores.append(score)

    return scores


async def keyword_search(
    db: AsyncSession,
    tenant_id: str,
    query: str,
    top_k: int = 10,
    document_id: Optional[str] = None,
    allowed_access_levels: Optional[Sequence[str]] = None,
) -> List[ScoredChunk]:
    """
    Retrieves top_k chunks matching query terms via BM25, strictly scoped to tenant_id
    and the caller's RBAC allowed_access_levels.
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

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
    if not rows:
        return []

    docs_tokens = [tokenize(chunk.text) for chunk, _ in rows]
    bm25_scores = compute_bm25_scores(query_tokens, docs_tokens)

    scored: List[ScoredChunk] = []
    for (chunk, doc_title), score in zip(rows, bm25_scores):
        if score <= 0.0:
            continue
        scored.append(
            ScoredChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_title=doc_title,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=score,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
        )

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]
