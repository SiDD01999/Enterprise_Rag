"""
app/perf/queue.py
=================
Enterprise System Design: Async Background Ingestion Job Queue

WHY THIS FILE EXISTS:
  Large document uploads (chunking + batch embedding + DB writes) can exceed HTTP
  load-balancer timeouts (504). Offloading ingestion to an async background task
  returns `202 Accepted` + `job_id` in <5ms while processing continues safely.
"""

import asyncio
import uuid
from typing import Dict, Literal, Optional

from pydantic import BaseModel, Field


class IngestJob(BaseModel):
    job_id: str = Field(default_factory=lambda: f"job-{uuid.uuid4().hex[:10]}")
    tenant_id: str
    title: str
    status: Literal["queued", "processing", "completed", "failed"] = "queued"
    document_id: Optional[str] = None
    total_chunks: Optional[int] = None
    error: Optional[str] = None


class IngestionJobManager:
    """Async-safe, tenant-isolated tracker for background ingestion jobs."""

    def __init__(self) -> None:
        self._jobs: Dict[str, IngestJob] = {}
        self._lock = asyncio.Lock()

    async def create_job(self, tenant_id: str, title: str) -> IngestJob:
        async with self._lock:
            job = IngestJob(tenant_id=tenant_id, title=title)
            self._jobs[job.job_id] = job
            return job.model_copy()

    async def get_job(self, job_id: str, tenant_id: str) -> Optional[IngestJob]:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.tenant_id != tenant_id:
                return None
            return job.model_copy()

    async def update_job(
        self,
        job_id: str,
        status: Literal["queued", "processing", "completed", "failed"],
        document_id: Optional[str] = None,
        total_chunks: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = status
            if document_id is not None:
                job.document_id = document_id
            if total_chunks is not None:
                job.total_chunks = total_chunks
            if error is not None:
                job.error = error

    async def reset(self) -> None:
        async with self._lock:
            self._jobs.clear()


job_manager = IngestionJobManager()
