"""
app/observability/router.py
===========================
FastAPI router exposing per-tenant token and cost usage metrics.
"""

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.auth.api_keys import Tenant
from app.auth.rate_limiter import authenticate_and_rate_limit
from app.observability.tracer import usage_tracker


class TenantUsageOut(BaseModel):
    client_id: str
    total_requests: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_cost_usd: float
    last_trace_id: Optional[str] = None


router = APIRouter(prefix="/observability", tags=["Observability"])


@router.get(
    "/usage",
    response_model=TenantUsageOut,
    summary="Get aggregated token and USD cost usage for the authenticated tenant",
)
async def get_my_usage(
    tenant: Tenant = Depends(authenticate_and_rate_limit),
):
    """Returns tenant-isolated token and cost attribution metrics."""
    usage = await usage_tracker.get_tenant_usage(tenant.client_id)
    return TenantUsageOut(
        client_id=tenant.client_id,
        total_requests=usage.total_requests,
        total_prompt_tokens=usage.total_prompt_tokens,
        total_completion_tokens=usage.total_completion_tokens,
        total_tokens=usage.total_tokens,
        total_cost_usd=usage.total_cost_usd,
        last_trace_id=usage.last_trace_id,
    )
