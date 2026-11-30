"""
app/ingestion/router.py
=======================
FastAPI router for the document ingestion pipeline.

POST /ingest — full pipeline: chunk → embed → store
GET  /documents — list documents owned by the authenticated tenant
GET  /documents/{id}/chunks — view chunks for a specific document

Design: This router is self-contained. It owns its request/response schemas,
its DB interactions, and its pipeline logic. Adding a new ingestion strategy
(e.g. PDF parsing) means editing ONLY this domain — nothing else.
"""

import time
from typing import List, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.rate_limiter import authenticate_and_rate_limit
from app.auth.api_keys import Tenant
from app.db.session import get_db
from app.db.models import Document, DocumentChunk
from app.ingestion.chunker import TextChunker
from app.ingestion.embedder import BaseEmbedder, EmbedderError, get_embedder
from app.logger import log_event, setup_logger
from app.perf.cache import response_cache
from app.perf.queue import IngestJob, job_manager

logger = setup_logger()

# Module-level embedder — initialized once at startup (like llm_client in main.py)
# Tests override this via dependency injection on the router
_embedder: Optional[BaseEmbedder] = None


def get_embedder_dep() -> BaseEmbedder:
    """FastAPI dependency that returns the active embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder


# ===========================================================================
# Request / Response Schemas (local to this domain)
# ===========================================================================

class IngestRequest(BaseModel):
    """Request body for POST /ingest."""
    text: str = Field(..., min_length=10, description="Raw text content to ingest")
    title: str = Field(..., min_length=1, max_length=255, description="Human-readable document title")
    source: Optional[str] = Field(None, max_length=500, description="Optional filename or URL")
    access_level: Literal["public", "internal", "confidential"] = Field(
        "internal", description="RBAC access tier for this document"
    )
    chunk_size: int = Field(1000, ge=100, le=8000, description="Max characters per chunk")
    chunk_overlap: int = Field(200, ge=0, le=1000, description="Overlap characters between chunks")


class ChunkOut(BaseModel):
    """Summary of one stored chunk (not the full text — keep responses lean)."""
    chunk_index: int
    text_preview: str   # First 100 chars — enough to verify content without huge payloads
    start_char: int
    end_char: int

    model_config = {"from_attributes": True}


class IngestResponse(BaseModel):
    """Response after successful document ingestion."""
    document_id: str
    title: str
    access_level: str
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    latency_ms: float


class DocumentSummary(BaseModel):
    """Summary of a stored document for list view."""
    id: str
    title: str
    source: Optional[str]
    access_level: str
    total_chunks: int
    embedding_model: str
    created_at: str

    model_config = {"from_attributes": True}


# ===========================================================================
# Router
# ===========================================================================

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post(
    "",
    response_model=IngestResponse,
    responses={
        401: {"description": "Missing or invalid API key"},
        422: {"description": "Text too short or invalid parameters"},
        502: {"description": "Embedding API failure"},
    },
    summary="Ingest a text document into the RAG pipeline",
)
async def ingest_document(
    request: IngestRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
):
    """
    Full ingestion pipeline in 4 steps:
      1. Chunk the input text (recursive character splitting)
      2. Batch-embed all chunks in a single API call
      3. Persist Document + all DocumentChunks to PostgreSQL
      4. Return summary (document_id, chunk count, latency)
    """
    start_time = time.perf_counter()

    # ── Step 0: Enforce RBAC on ingestion access_level ──────────────────────
    if request.access_level not in tenant.allowed_access_levels:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "FORBIDDEN_ACCESS_LEVEL",
                "detail": (
                    f"Role '{tenant.role}' cannot ingest documents with "
                    f"access_level='{request.access_level}'."
                ),
            },
        )

    # ── Step 1: Chunk ───────────────────────────────────────────────────────
    chunker = TextChunker(
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )
    chunks = chunker.split(request.text)

    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "EMPTY_CHUNKS", "detail": "Text produced no usable chunks after splitting."},
        )

    # ── Step 2: Batch Embed ─────────────────────────────────────────────────
    # ONE API call for ALL chunks — not N separate calls
    chunk_texts = [c.text for c in chunks]
    try:
        embeddings = await embedder.embed_batch(chunk_texts)
    except EmbedderError as exc:
        log_event(logger, level="error", event="embedding_failure",
                  client_id=tenant.client_id, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"error": "EMBEDDING_FAILED", "detail": str(exc)},
        )

    # ── Step 3: Persist to Database ─────────────────────────────────────────
    # Create parent Document record first
    doc = Document(
        tenant_id=tenant.client_id,
        access_level=request.access_level,
        title=request.title,
        source=request.source,
        total_chunks=len(chunks),
        embedding_model=embedder.model_name,
    )
    db.add(doc)
    await db.flush()  # Get doc.id assigned without full commit

    # Create all chunk records
    for chunk, embedding_vector in zip(chunks, embeddings):
        db_chunk = DocumentChunk(
            document_id=doc.id,
            tenant_id=tenant.client_id,
            access_level=request.access_level,
            chunk_index=chunk.index,
            text=chunk.text,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            embedding=embedding_vector,  # List[float] stored as JSON
            embedding_model=embedder.model_name,
        )
        db.add(db_chunk)

    await db.commit()
    await db.refresh(doc)

    # Invalidate tenant's cached RAG answers so new knowledge is visible immediately
    await response_cache.invalidate_tenant(tenant.client_id)

    # ── Step 4: Log & Return ────────────────────────────────────────────────
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    log_event(
        logger,
        level="info",
        event="ingest_success",
        client_id=tenant.client_id,
        document_id=doc.id,
        title=request.title,
        total_chunks=len(chunks),
        embedding_model=embedder.model_name,
        latency_ms=latency_ms,
    )

    return IngestResponse(
        document_id=doc.id,
        title=doc.title,
        access_level=doc.access_level,
        total_chunks=len(chunks),
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
        embedding_model=embedder.model_name,
        latency_ms=latency_ms,
    )


async def _run_async_ingestion_job(
    job_id: str,
    request: IngestRequest,
    tenant: Tenant,
    embedder: BaseEmbedder,
    db_dep,
) -> None:
    """Background worker that chunks, batch-embeds, persists, and invalidates tenant cache."""
    await job_manager.update_job(job_id, status="processing")
    try:
        chunker = TextChunker(
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        chunks = chunker.split(request.text)
        if not chunks:
            await job_manager.update_job(
                job_id, status="failed", error="Text produced no usable chunks."
            )
            return

        embeddings = await embedder.embed_batch([c.text for c in chunks])

        async for db in db_dep():
            doc = Document(
                tenant_id=tenant.client_id,
                access_level=request.access_level,
                title=request.title,
                source=request.source,
                total_chunks=len(chunks),
                embedding_model=embedder.model_name,
            )
            db.add(doc)
            await db.flush()

            for chunk, embedding_vector in zip(chunks, embeddings):
                db.add(
                    DocumentChunk(
                        document_id=doc.id,
                        tenant_id=tenant.client_id,
                        access_level=request.access_level,
                        chunk_index=chunk.index,
                        text=chunk.text,
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        embedding=embedding_vector,
                        embedding_model=embedder.model_name,
                    )
                )
            await db.commit()
            await db.refresh(doc)
            doc_id = doc.id
            break

        await response_cache.invalidate_tenant(tenant.client_id)
        await job_manager.update_job(
            job_id,
            status="completed",
            document_id=doc_id,
            total_chunks=len(chunks),
        )
    except Exception as exc:
        await job_manager.update_job(job_id, status="failed", error=str(exc))


@router.post(
    "/async",
    response_model=IngestJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a document for asynchronous background ingestion (202 Accepted)",
)
async def ingest_document_async(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
):
    """Returns 202 Accepted + job_id immediately while processing runs in background."""
    if request.access_level not in tenant.allowed_access_levels:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "FORBIDDEN_ACCESS_LEVEL",
                "detail": (
                    f"Role '{tenant.role}' cannot ingest documents with "
                    f"access_level='{request.access_level}'."
                ),
            },
        )

    job = await job_manager.create_job(tenant_id=tenant.client_id, title=request.title)
    db_dep = http_request.app.dependency_overrides.get(get_db, get_db)
    background_tasks.add_task(
        _run_async_ingestion_job,
        job.job_id,
        request,
        tenant,
        embedder,
        db_dep,
    )
    return job


@router.get(
    "/jobs/{job_id}",
    response_model=IngestJob,
    responses={404: {"description": "Ingestion job not found or forbidden"}},
    summary="Poll status of an async ingestion job",
)
async def get_ingestion_job_status(
    job_id: str,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
):
    """IDOR-safe lookup of an async ingestion job."""
    job = await job_manager.get_job(job_id=job_id, tenant_id=tenant.client_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "JOB_NOT_FOUND",
                "detail": "Ingestion job does not exist or belongs to another tenant.",
            },
        )
    return job


@router.get(
    "/documents",
    response_model=List[DocumentSummary],
    responses={401: {"description": "Missing or invalid API key"}},
    summary="List all documents ingested by this tenant",
)
async def list_documents(
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
):
    """Lists all documents owned by the authenticated tenant & permitted by role (RBAC)."""
    stmt = (
        select(Document)
        .where(
            Document.tenant_id == tenant.client_id,
            Document.access_level.in_(tenant.allowed_access_levels),
        )
        .order_by(Document.created_at.desc())
        .limit(50)
    )
    result = await db.execute(stmt)
    docs = result.scalars().all()
    return [
        DocumentSummary(
            id=d.id,
            title=d.title,
            source=d.source,
            access_level=d.access_level,
            total_chunks=d.total_chunks,
            embedding_model=d.embedding_model,
            created_at=d.created_at.isoformat(),
        )
        for d in docs
    ]


@router.get(
    "/documents/{document_id}/chunks",
    response_model=List[ChunkOut],
    responses={
        401: {"description": "Missing or invalid API key"},
        404: {"description": "Document not found or belongs to another tenant"},
    },
    summary="View chunks for a specific document",
)
async def get_document_chunks(
    document_id: str,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
):
    """
    Returns chunk previews for a document — IDOR-safe & RBAC-safe.
    Does not return full embedding vectors (too large for HTTP responses).
    """
    # First verify document belongs to this tenant AND user role is allowed
    doc_stmt = select(Document).where(
        Document.id == document_id,
        Document.tenant_id == tenant.client_id,
        Document.access_level.in_(tenant.allowed_access_levels),
    )
    doc_result = await db.execute(doc_stmt)
    doc = doc_result.scalar_one_or_none()

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "DOCUMENT_NOT_FOUND",
                    "detail": "Document does not exist or belongs to another tenant."},
        )

    chunk_stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
    )
    chunk_result = await db.execute(chunk_stmt)
    chunks = chunk_result.scalars().all()

    return [
        ChunkOut(
            chunk_index=c.chunk_index,
            text_preview=c.text[:100] + ("..." if len(c.text) > 100 else ""),
            start_char=c.start_char,
            end_char=c.end_char,
        )
        for c in chunks
    ]
