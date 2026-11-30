"""
app/perf/cache.py
=================
Enterprise System Design: Tenant + RBAC-Scoped TTL + LRU Response Cache

WHY THIS FILE EXISTS:
  Repeated identical RAG queries waste embedding + LLM tokens and add ~800ms
  latency. Caching serves repeat hits in <1ms at $0.00 cost.

CRITICAL SECURITY DESIGN:
  The cache key MUST include (tenant_id, sorted(allowed_access_levels), ...).
  If you cache by `question` alone, an admin's confidential answer leaks to a
  viewer asking the same question.

CACHE INVALIDATION:
  Whenever a tenant ingests a new document, `invalidate_tenant(tenant_id)`
  evicts all cached entries for that tenant so stale answers are never served.
"""

import asyncio
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence


def build_cache_key(
    tenant_id: str,
    allowed_access_levels: Sequence[str],
    question: str,
    top_k: int,
    strict_grounding: bool,
    document_id: Optional[str] = None,
) -> str:
    """Builds a deterministic SHA-256 cache key isolated by tenant and RBAC role."""
    levels_str = ",".join(sorted(allowed_access_levels))
    normalized_q = " ".join(question.strip().lower().split())
    raw = f"{tenant_id}|{levels_str}|{top_k}|{strict_grounding}|{document_id or ''}|{normalized_q}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class _CacheEntry:
    tenant_id: str
    expires_at: float
    payload: Dict[str, Any]


class ResponseCache:
    """Async-safe in-memory LRU + TTL cache with per-tenant invalidation."""

    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 1000) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if time.monotonic() > entry.expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return dict(entry.payload)

    async def set(self, key: str, tenant_id: str, payload: Dict[str, Any]) -> None:
        async with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(
                tenant_id=tenant_id,
                expires_at=time.monotonic() + self.ttl_seconds,
                payload=dict(payload),
            )
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    async def invalidate_tenant(self, tenant_id: str) -> int:
        """Evicts all cached entries belonging to tenant_id without touching others."""
        async with self._lock:
            keys_to_delete = [
                k for k, v in self._store.items() if v.tenant_id == tenant_id
            ]
            for k in keys_to_delete:
                del self._store[k]
            return len(keys_to_delete)

    async def reset(self) -> None:
        async with self._lock:
            self._store.clear()


response_cache = ResponseCache(ttl_seconds=300.0, max_size=1000)
