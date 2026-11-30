"""
app/observability/tracer.py
===========================
Enterprise System Design: End-to-End Request Tracing, Spans & Cost Attribution

WHY THIS FILE EXISTS:
  1. Per-Stage Spans: Knowing a request took 4.8s isn't enough. Wrapping each
     stage (guardrail, embed, vector, bm25, llm) in `with trace.span(...)` reveals
     exactly where latency lives.
  2. Cost Attribution: Maps (model, prompt_tokens, completion_tokens) to USD cost
     and aggregates usage per tenant so Finance & Ops can spot noisy spenders.
"""

import asyncio
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional


# USD per 1,000,000 tokens (input, output)
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-3-flash-preview": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "mock-deterministic": (0.0, 0.0),
    "mock-model": (0.0, 0.0),
    "none (short-circuit)": (0.0, 0.0),
}


def estimate_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Computes estimated USD cost from token counts and model pricing."""
    if model.startswith("mock"):
        return 0.0
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    cost = (prompt_tokens / 1_000_000) * in_price + (
        completion_tokens / 1_000_000
    ) * out_price
    return round(cost, 8)


@dataclass
class SpanRecord:
    name: str
    duration_ms: float


@dataclass
class RequestTrace:
    """Lightweight OpenTelemetry-style trace collecting sequential stage spans."""

    trace_id: str = field(default_factory=lambda: f"req-{uuid.uuid4().hex[:12]}")
    spans: List[SpanRecord] = field(default_factory=list)

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Measures wall-clock duration of a pipeline stage, even on exceptions."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
            self.spans.append(SpanRecord(name=name, duration_ms=elapsed_ms))

    def to_dict(self) -> Dict[str, float]:
        """Returns {span_name: duration_ms} for structured logs and API responses."""
        return {s.name: s.duration_ms for s in self.spans}


@dataclass
class TenantUsage:
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    last_trace_id: Optional[str] = None


class UsageTracker:
    """Async-safe in-memory per-tenant token and cost accumulator."""

    def __init__(self) -> None:
        self._usage: Dict[str, TenantUsage] = {}
        self._lock = asyncio.Lock()

    async def record(
        self,
        client_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        cost_usd: float,
        trace_id: str,
    ) -> None:
        async with self._lock:
            entry = self._usage.setdefault(client_id, TenantUsage())
            entry.total_requests += 1
            entry.total_prompt_tokens += prompt_tokens
            entry.total_completion_tokens += completion_tokens
            entry.total_tokens += total_tokens
            entry.total_cost_usd = round(entry.total_cost_usd + cost_usd, 8)
            entry.last_trace_id = trace_id

    async def get_tenant_usage(self, client_id: str) -> TenantUsage:
        async with self._lock:
            entry = self._usage.get(client_id)
            if entry is None:
                return TenantUsage()
            return TenantUsage(
                total_requests=entry.total_requests,
                total_prompt_tokens=entry.total_prompt_tokens,
                total_completion_tokens=entry.total_completion_tokens,
                total_tokens=entry.total_tokens,
                total_cost_usd=entry.total_cost_usd,
                last_trace_id=entry.last_trace_id,
            )

    async def reset(self) -> None:
        async with self._lock:
            self._usage.clear()


usage_tracker = UsageTracker()
