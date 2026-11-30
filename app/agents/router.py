"""
app/agents/router.py
====================
FastAPI router for Bounded ReAct Agent execution and HITL approval gates.

Endpoints:
  POST /agent/run             — Start a bounded ReAct agent run
  POST /agent/approve/{run_id} — Approve or reject a paused HITL tool call
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.react_agent import (
    AgentRunState,
    AgentStepLog,
    agent_store,
    resume_after_approval,
    run_react_loop,
)
from app.agents.tools import ToolContext
from app.auth.api_keys import Tenant
from app.auth.rate_limiter import authenticate_and_rate_limit
from app.db.session import get_db
from app.generation.guardrails import GuardrailViolation, check_input_guardrails
from app.generation.llm_client import LLMClientError, LLMTimeoutError
from app.ingestion.embedder import BaseEmbedder
from app.ingestion.router import get_embedder_dep
from app.logger import log_event, setup_logger
from app.schemas import ErrorResponse

logger = setup_logger()


class AgentRunRequest(BaseModel):
    goal: str = Field(..., min_length=3, description="User goal for the agent")
    max_steps: int = Field(5, ge=1, le=10, description="Hard step budget")


class AgentApproveRequest(BaseModel):
    approved: bool = Field(..., description="True to execute pending tool, False to reject")


class AgentRunResponse(BaseModel):
    run_id: str
    status: str
    steps_executed: int
    max_steps: int
    pending_tool: Optional[str] = None
    pending_args: Dict[str, Any] = Field(default_factory=dict)
    final_answer: Optional[str] = None
    steps: List[AgentStepLog] = Field(default_factory=list)


def _to_response(state: AgentRunState) -> AgentRunResponse:
    return AgentRunResponse(
        run_id=state.run_id,
        status=state.status,
        steps_executed=len(state.steps),
        max_steps=state.max_steps,
        pending_tool=state.pending_tool,
        pending_args=state.pending_args,
        final_answer=state.final_answer,
        steps=state.steps,
    )


router = APIRouter(prefix="/agent", tags=["Agentic RAG"])


@router.post(
    "/run",
    response_model=AgentRunResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Blocked by input guardrail"},
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        502: {"model": ErrorResponse, "description": "LLM provider error"},
        504: {"model": ErrorResponse, "description": "LLM request timeout"},
    },
    summary="Execute a bounded ReAct agent with HITL approval gates",
)
async def run_agent(
    request: AgentRunRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
):
    import app.main as main_module

    if main_module.llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="CLIENT_NOT_INITIALIZED",
                detail="LLM client was not initialized properly.",
            ).model_dump(),
        )

    try:
        check_input_guardrails(request.goal)
    except GuardrailViolation as exc:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(error="GUARDRAIL_BLOCKED", detail=str(exc)).model_dump(),
        )

    ctx = ToolContext(db=db, embedder=embedder, tenant=tenant)
    state = AgentRunState(
        tenant_id=tenant.client_id,
        goal=request.goal,
        max_steps=request.max_steps,
    )

    try:
        result_state = await run_react_loop(main_module.llm_client, ctx, state)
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

    log_event(
        logger,
        level="info",
        event="agent_run_update",
        client_id=tenant.client_id,
        run_id=result_state.run_id,
        status=result_state.status,
        steps_executed=len(result_state.steps),
    )
    return _to_response(result_state)


@router.post(
    "/approve/{run_id}",
    response_model=AgentRunResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Run is not pending approval"},
        404: {"model": ErrorResponse, "description": "Agent run not found or forbidden"},
    },
    summary="Approve or reject a paused Human-in-the-Loop (HITL) tool call",
)
async def approve_agent_run(
    run_id: str,
    request: AgentApproveRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
):
    import app.main as main_module

    if main_module.llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="CLIENT_NOT_INITIALIZED",
                detail="LLM client was not initialized properly.",
            ).model_dump(),
        )

    state = await agent_store.get(run_id=run_id, tenant_id=tenant.client_id)
    if state is None:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(
                error="AGENT_RUN_NOT_FOUND",
                detail="Agent run does not exist or belongs to another tenant.",
            ).model_dump(),
        )

    if state.status != "pending_approval":
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="NOT_PENDING_APPROVAL",
                detail=f"Agent run '{run_id}' is in status '{state.status}', not 'pending_approval'.",
            ).model_dump(),
        )

    ctx = ToolContext(db=db, embedder=embedder, tenant=tenant)
    result_state = await resume_after_approval(
        llm_client=main_module.llm_client,
        ctx=ctx,
        state=state,
        approved=request.approved,
    )
    return _to_response(result_state)
