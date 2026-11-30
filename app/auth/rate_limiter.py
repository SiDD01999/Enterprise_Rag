import asyncio
import time
from collections import deque
from typing import Dict, Tuple
from fastapi import Depends, HTTPException, status

from app.auth.api_keys import Tenant, verify_api_key


class SlidingWindowRateLimiter:
    """In-memory sliding window rate limiter for multi-tenant LLM traffic protection.
    
    Enterprise System Design Principle:
    - Protects expensive upstream LLM quotas and prevents the 'Noisy Neighbor' problem.
    - Sliding window provides smooth throttling without the 2x burst vulnerability
      inherent in fixed-window algorithms.
    """

    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = window_seconds
        self._history: Dict[str, deque] = {}
        self._lock = asyncio.Lock()

    async def check_rate_limit(
        self, client_id: str, limit_per_minute: int
    ) -> Tuple[bool, int, int]:
        """Evaluates whether a client request is allowed under their tier limit.
        
        Returns:
            (is_allowed: bool, remaining_requests: int, retry_after_seconds: int)
        """
        async with self._lock:
            now = time.monotonic()
            cutoff = now - self.window_seconds

            if client_id not in self._history:
                self._history[client_id] = deque()

            queue = self._history[client_id]

            # Evict timestamps older than the sliding window
            while queue and queue[0] <= cutoff:
                queue.popleft()

            current_count = len(queue)

            if current_count >= limit_per_minute:
                # Calculate time until the oldest request falls outside the window
                oldest_timestamp = queue[0]
                retry_after = max(1, int(oldest_timestamp + self.window_seconds - now) + 1)
                return False, 0, retry_after

            # Allow request and record timestamp
            queue.append(now)
            remaining = limit_per_minute - (current_count + 1)
            return True, remaining, 0

    async def reset(self) -> None:
        """Clears all tracking history (primarily for test fixture isolation)."""
        async with self._lock:
            self._history.clear()


# Global in-memory rate limiter instance
rate_limiter = SlidingWindowRateLimiter(window_seconds=60.0)


async def authenticate_and_rate_limit(
    tenant: Tenant = Depends(verify_api_key),
) -> Tenant:
    """Composite FastAPI dependency executing authentication followed by tier rate limiting."""
    is_allowed, remaining, retry_after = await rate_limiter.check_rate_limit(
        client_id=tenant.client_id,
        limit_per_minute=tenant.rate_limit_per_minute,
    )

    if not is_allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "RATE_LIMIT_EXCEEDED",
                "detail": (
                    f"Rate limit exceeded for tenant '{tenant.client_id}' "
                    f"({tenant.rate_limit_per_minute} req/min). Try again in {retry_after}s."
                ),
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )

    return tenant
