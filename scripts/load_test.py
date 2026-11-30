"""
scripts/load_test.py
====================
Concurrent async load tester & p50/p95/p99 bottleneck profiler.

Usage:
  python -m scripts.load_test --url http://127.0.0.1:8000/rag/chat --requests 50 --concurrency 10
"""

import argparse
import asyncio
import math
import time
from typing import Dict, List

import httpx


def compute_percentile(sorted_values: List[float], pct: float) -> float:
    """Computes the p-th percentile (0-100) from a pre-sorted list of latencies."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    idx = math.ceil((pct / 100.0) * len(sorted_values)) - 1
    idx = max(0, min(idx, len(sorted_values) - 1))
    return round(sorted_values[idx], 2)


def summarize_latencies(latencies_ms: List[float], total_wall_s: float) -> Dict[str, float]:
    ordered = sorted(latencies_ms)
    count = len(ordered)
    return {
        "requests": count,
        "rps": round(count / total_wall_s, 2) if total_wall_s > 0 else 0.0,
        "min_ms": round(ordered[0], 2) if ordered else 0.0,
        "p50_ms": compute_percentile(ordered, 50),
        "p95_ms": compute_percentile(ordered, 95),
        "p99_ms": compute_percentile(ordered, 99),
        "max_ms": round(ordered[-1], 2) if ordered else 0.0,
    }


async def run_load_test(
    url: str, api_key: str, question: str, total_requests: int, concurrency: int
) -> Dict[str, float]:
    sem = asyncio.Semaphore(concurrency)
    latencies: List[float] = []
    errors = 0

    async def _worker(client: httpx.AsyncClient) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                res = await client.post(
                    url,
                    json={"question": question, "top_k": 3},
                    headers={"X-API-Key": api_key},
                )
                if res.status_code >= 400:
                    errors += 1
            except Exception:
                errors += 1
            latencies.append((time.perf_counter() - t0) * 1000)

    wall_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=30.0) as client:
        await asyncio.gather(*(_worker(client) for _ in range(total_requests)))
    wall_s = time.perf_counter() - wall_start

    summary = summarize_latencies(latencies, wall_s)
    summary["errors"] = errors
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG API p50/p95/p99 Load Profiler")
    parser.add_argument("--url", default="http://127.0.0.1:8000/rag/chat")
    parser.add_argument("--api-key", default="enterprise-key-999")
    parser.add_argument("--question", default="What is the holiday policy?")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    result = asyncio.run(
        run_load_test(args.url, args.api_key, args.question, args.requests, args.concurrency)
    )
    print("Load Test Summary:", result)
