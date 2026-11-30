"""
app/retrieval/router.py
=======================
FastAPI router for Hybrid Retrieval and Grounded RAG Question Answering.

Endpoints:
  POST /retrieve  — Returns top-K hybrid-ranked chunks (Vector + BM25 + RRF)
  POST /rag/chat  — Retrieves top-K chunks, injects into QA_WITH_CONTEXT_TEMPLATE,
                    and generates a grounded answer with source citations.
"""

import time
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.api_keys import Tenant
from app.auth.rate_limiter import authenticate_and_rate_limit
from app.db.session import get_db
from app.generation.grounding import verify_and_clean_citations
from app.generation.guardrails import GuardrailViolation, check_input_guardrails, redact_pii
from app.generation.llm_client import LLMClientError, LLMTimeoutError
from app.generation.prompt_builder import QA_WITH_CONTEXT_TEMPLATE
from app.ingestion.embedder import BaseEmbedder, EmbedderError
from app.ingestion.router import get_embedder_dep
from app.logger import log_event, setup_logger
from app.observability.tracer import RequestTrace, estimate_cost_usd, usage_tracker
from app.perf.cache import build_cache_key, response_cache
from app.retrieval.hybrid import HybridChunkResult, hybrid_search
from app.schemas import ErrorResponse, TokenUsage

logger = setup_logger()


# ===========================================================================
# Request / Response Schemas (local to retrieval domain)
# ===========================================================================

class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to return")
    document_id: Optional[str] = Field(None, description="Optional document ID filter")


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    text: str
    rrf_score: float
    vector_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


class RetrieveResponse(BaseModel):
    query: str
    total_results: int
    results: List[RetrievedChunkOut]
    latency_ms: float


class RAGChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer from ingested docs")
    top_k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve")
    document_id: Optional[str] = Field(None, description="Optional document ID filter")
    strict_grounding: bool = Field(
        False,
        description="If True, block response when any hallucinated citation [N] is detected",
    )


class RAGChatResponse(BaseModel):
    answer: str
    model: str
    sources: List[RetrievedChunkOut]
    grounded: bool = True
    citations_valid: bool = True
    valid_citations: List[int] = Field(default_factory=list)
    invalid_citations: List[int] = Field(default_factory=list)
    guardrail_flags: List[str] = Field(default_factory=list)
    trace_id: Optional[str] = None
    spans_ms: Dict[str, float] = Field(default_factory=dict)
    estimated_cost_usd: float = 0.0
    cache_hit: bool = False
    tokens: TokenUsage
    latency_ms: float


def _to_chunk_out(item: HybridChunkResult) -> RetrievedChunkOut:
    return RetrievedChunkOut(
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        document_title=item.document_title,
        chunk_index=item.chunk_index,
        text=item.text,
        rrf_score=round(item.rrf_score, 6),
        vector_rank=item.vector_rank,
        keyword_rank=item.keyword_rank,
    )


# ===========================================================================
# Router
# ===========================================================================

router = APIRouter(tags=["Retrieval & RAG"])


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "Embedding API failure"},
    },
    summary="Hybrid search (Vector + BM25 + RRF) over tenant documents",
)
async def retrieve_chunks(
    request: RetrieveRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
):
    """Searches the authenticated tenant's ingested chunks using Hybrid Search + RRF."""
    start_time = time.perf_counter()

    try:
        results = await hybrid_search(
            db=db,
            embedder=embedder,
            tenant_id=tenant.client_id,
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            allowed_access_levels=tenant.allowed_access_levels,
        )
    except EmbedderError as exc:
        log_event(logger, level="error", event="retrieve_embedding_failure",
                  client_id=tenant.client_id, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(error="EMBEDDING_FAILED", detail=str(exc)).model_dump(),
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    log_event(
        logger,
        level="info",
        event="retrieve_success",
        client_id=tenant.client_id,
        total_results=len(results),
        latency_ms=latency_ms,
    )

    return RetrieveResponse(
        query=request.query,
        total_results=len(results),
        results=[_to_chunk_out(r) for r in results],
        latency_ms=latency_ms,
    )


@router.post(
    "/rag/chat",
    response_model=RAGChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Blocked by input guardrail"},
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "Embedding or LLM provider error"},
        504: {"model": ErrorResponse, "description": "LLM request timeout"},
    },
    summary="Retrieve relevant chunks and generate a grounded, citation-verified answer",
)
async def rag_chat(
    request: RAGChatRequest,
    http_request: Request,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
):
    """End-to-end grounded RAG: Input Guardrail -> Hybrid Retrieval -> Cited LLM -> Verify & Redact."""
    import app.main as main_module

    if main_module.llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="CLIENT_NOT_INITIALIZED",
                detail="LLM client was not initialized properly.",
            ).model_dump(),
        )

    start_time = time.perf_counter()
    trace_id = getattr(http_request.state, "trace_id", None)
    trace = RequestTrace(trace_id=trace_id) if trace_id else RequestTrace()

    # 0. Pre-LLM Input Guardrail (blocks prompt injection before spending tokens)
    try:
        with trace.span("guardrail.input"):
            check_input_guardrails(request.question)
    except GuardrailViolation as exc:
        log_event(
            logger,
            level="warning",
            event="guardrail_blocked",
            trace_id=trace.trace_id,
            client_id=tenant.client_id,
            rule=exc.rule_name,
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(error="GUARDRAIL_BLOCKED", detail=str(exc)).model_dump(),
        )

    # 0b. Tenant + RBAC-scoped TTL Cache Lookup
    cache_key = build_cache_key(
        tenant_id=tenant.client_id,
        allowed_access_levels=tenant.allowed_access_levels,
        question=request.question,
        top_k=request.top_k,
        strict_grounding=request.strict_grounding,
        document_id=request.document_id,
    )
    with trace.span("cache.lookup"):
        cached = await response_cache.get(cache_key)
    if cached is not None:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        cached_flags = list(cached.get("guardrail_flags", [])) + ["cache_hit"]
        return RAGChatResponse(
            answer=cached["answer"],
            model=cached["model"],
            sources=[RetrievedChunkOut(**s) for s in cached["sources"]],
            grounded=cached["grounded"],
            citations_valid=cached["citations_valid"],
            valid_citations=cached["valid_citations"],
            invalid_citations=cached["invalid_citations"],
            guardrail_flags=cached_flags,
            trace_id=trace.trace_id,
            spans_ms=trace.to_dict(),
            estimated_cost_usd=0.0,
            cache_hit=True,
            tokens=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            latency_ms=latency_ms,
        )

    # 1. Hybrid Retrieval (tenant-isolated + RBAC-filtered)
    try:
        retrieved = await hybrid_search(
            db=db,
            embedder=embedder,
            tenant_id=tenant.client_id,
            query=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
            allowed_access_levels=tenant.allowed_access_levels,
            trace=trace,
        )
    except EmbedderError as exc:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(error="EMBEDDING_FAILED", detail=str(exc)).model_dump(),
        )

    # 2. Short-circuit if 0 relevant chunks found (prevents hallucination at $0 LLM cost)
    if not retrieved:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        await usage_tracker.record(
            client_id=tenant.client_id,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            trace_id=trace.trace_id,
        )
        return RAGChatResponse(
            answer="Information not available in context.",
            model="none (short-circuit)",
            sources=[],
            grounded=True,
            citations_valid=True,
            valid_citations=[],
            invalid_citations=[],
            guardrail_flags=["empty_context_short_circuit"],
            trace_id=trace.trace_id,
            spans_ms=trace.to_dict(),
            estimated_cost_usd=0.0,
            tokens=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            latency_ms=latency_ms,
        )

    # 3. Build numbered context string [1], [2], ... for citation verification
    context_str = "\n\n".join(
        f"[{idx}] ({c.document_title}, chunk {c.chunk_index}):\n{c.text}"
        for idx, c in enumerate(retrieved, start=1)
    )

    system_prompt, user_prompt = QA_WITH_CONTEXT_TEMPLATE.format(
        context=context_str,
        question=request.question,
    )

    # 4. Generate grounded answer
    try:
        with trace.span("generation.llm"):
            result = await main_module.llm_client.generate(
                prompt=user_prompt,
                system_prompt=system_prompt,
            )
    except LLMTimeoutError as exc:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content=ErrorResponse(error="LLM_TIMEOUT", detail=str(exc)).model_dump(),
        )
    except LLMClientError as exc:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(error="LLM_PROVIDER_ERROR", detail=str(exc)).model_dump(),
        )

    # 5. Citation Verification + Output PII Redaction
    with trace.span("guardrail.output"):
        grounding = verify_and_clean_citations(
            answer=result.text,
            num_sources=len(retrieved),
            strict_grounding=request.strict_grounding,
        )
        cleaned_answer, guardrail_flags = redact_pii(grounding.answer)
        if not grounding.citations_valid:
            guardrail_flags.append("invalid_citations_detected")

    cost_usd = estimate_cost_usd(
        result.model, result.prompt_tokens, result.completion_tokens
    )
    await usage_tracker.record(
        client_id=tenant.client_id,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        cost_usd=cost_usd,
        trace_id=trace.trace_id,
    )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    spans_ms = trace.to_dict()
    log_event(
        logger,
        level="info",
        event="rag_chat_success",
        trace_id=trace.trace_id,
        client_id=tenant.client_id,
        sources_count=len(retrieved),
        grounded=grounding.grounded,
        citations_valid=grounding.citations_valid,
        guardrail_flags=guardrail_flags,
        spans_ms=spans_ms,
        estimated_cost_usd=cost_usd,
        latency_ms=latency_ms,
        total_tokens=result.total_tokens,
    )

    response_obj = RAGChatResponse(
        answer=cleaned_answer,
        model=result.model,
        sources=[_to_chunk_out(r) for r in retrieved],
        grounded=grounding.grounded,
        citations_valid=grounding.citations_valid,
        valid_citations=grounding.valid_citations,
        invalid_citations=grounding.invalid_citations,
        guardrail_flags=guardrail_flags,
        trace_id=trace.trace_id,
        spans_ms=spans_ms,
        estimated_cost_usd=cost_usd,
        cache_hit=False,
        tokens=TokenUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        ),
        latency_ms=latency_ms,
    )
    await response_cache.set(
        cache_key,
        tenant.client_id,
        {
            "answer": response_obj.answer,
            "model": response_obj.model,
            "sources": [s.model_dump() for s in response_obj.sources],
            "grounded": response_obj.grounded,
            "citations_valid": response_obj.citations_valid,
            "valid_citations": response_obj.valid_citations,
            "invalid_citations": response_obj.invalid_citations,
            "guardrail_flags": response_obj.guardrail_flags,
        },
    )
    return response_obj
