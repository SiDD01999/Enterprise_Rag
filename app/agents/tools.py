"""
app/agents/tools.py
===================
Enterprise System Design: Risk-Tiered Agent Tool Registry

WHY THIS FILE EXISTS:
  Separates read-only tools (safe to auto-execute) from write/side-effect tools
  (requires_approval=True for Human-in-the-Loop gates).
  Every tool receives ToolContext carrying the authenticated Tenant so RBAC and
  tenant isolation are automatically enforced inside tool calls.
"""

import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict

from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.api_keys import Tenant
from app.ingestion.embedder import BaseEmbedder
from app.observability.tracer import usage_tracker
from app.retrieval.hybrid import hybrid_search


@dataclass
class ToolContext:
    db: AsyncSession
    embedder: BaseEmbedder
    tenant: Tenant


@dataclass
class AgentTool:
    name: str
    description: str
    requires_approval: bool
    handler: Callable[..., Awaitable[str]]


async def tool_search_docs(ctx: ToolContext, query: str, top_k: int = 3) -> str:
    """Read-only hybrid search scoped to the caller's tenant and RBAC clearance."""
    results = await hybrid_search(
        db=ctx.db,
        embedder=ctx.embedder,
        tenant_id=ctx.tenant.client_id,
        query=query,
        top_k=top_k,
        allowed_access_levels=ctx.tenant.allowed_access_levels,
    )
    if not results:
        return "No matching documents found."
    return "\n".join(
        f"[{r.document_title} | chunk {r.chunk_index}]: {r.text}"
        for r in results
    )


async def tool_get_usage_stats(ctx: ToolContext) -> str:
    """Read-only lookup of the tenant's token and USD cost usage."""
    usage = await usage_tracker.get_tenant_usage(ctx.tenant.client_id)
    return (
        f"Tenant {ctx.tenant.client_id}: requests={usage.total_requests}, "
        f"tokens={usage.total_tokens}, cost_usd=${usage.total_cost_usd}"
    )


async def tool_create_support_ticket(
    ctx: ToolContext, title: str, priority: str = "P2"
) -> str:
    """High-risk write tool: creates an external support ticket (requires HITL approval)."""
    ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
    return (
        f"Created ticket {ticket_id} (priority={priority}) for tenant "
        f"'{ctx.tenant.client_id}': {title}"
    )


TOOL_REGISTRY: Dict[str, AgentTool] = {
    "search_docs": AgentTool(
        name="search_docs",
        description="Search tenant knowledge base. Args: query (str), top_k (int, optional).",
        requires_approval=False,
        handler=tool_search_docs,
    ),
    "get_usage_stats": AgentTool(
        name="get_usage_stats",
        description="Get current token and cost usage for this tenant. Args: none.",
        requires_approval=False,
        handler=tool_get_usage_stats,
    ),
    "create_support_ticket": AgentTool(
        name="create_support_ticket",
        description="Create a support ticket (requires human approval). Args: title (str), priority (str).",
        requires_approval=True,
        handler=tool_create_support_ticket,
    ),
}
