"""
app/agents/react_agent.py
=========================
Enterprise System Design: Bounded ReAct Loop with Human-in-the-Loop (HITL) Gates

WHY THIS FILE EXISTS:
  - Bounded Step Budget (`max_steps`): Prevents infinite tool loops & runaway bills.
  - Structured Action Decisions: Uses Pydantic `generate_structured` so tool calls
    are always schema-validated.
  - HITL Pause/Resume: Tools with `requires_approval=True` pause execution and
    persist state until an authorized human approves or rejects via `/agent/approve/{id}`.
"""

import asyncio
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.agents.tools import TOOL_REGISTRY, ToolContext
from app.generation.llm_client import BaseLLMClient


class AgentDecision(BaseModel):
    """Structured output schema for each ReAct reasoning step."""
    thought: str = Field(..., description="Brief reasoning for the next step")
    action: Literal["tool_call", "final_answer"]
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    final_answer: Optional[str] = None


class AgentStepLog(BaseModel):
    step: int
    thought: str
    action: str
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    observation: Optional[str] = None


class AgentRunState(BaseModel):
    run_id: str = Field(default_factory=lambda: f"run-{uuid.uuid4().hex[:10]}")
    tenant_id: str
    goal: str
    status: Literal[
        "running", "completed", "pending_approval", "budget_exhausted", "rejected"
    ] = "running"
    max_steps: int = 5
    steps: List[AgentStepLog] = Field(default_factory=list)
    pending_thought: Optional[str] = None
    pending_tool: Optional[str] = None
    pending_args: Dict[str, Any] = Field(default_factory=dict)
    final_answer: Optional[str] = None


class AgentRunStore:
    """Async-safe, tenant-isolated in-memory store for paused/completed agent runs."""

    def __init__(self) -> None:
        self._runs: Dict[str, AgentRunState] = {}
        self._lock = asyncio.Lock()

    async def save(self, state: AgentRunState) -> None:
        async with self._lock:
            self._runs[state.run_id] = state

    async def get(self, run_id: str, tenant_id: str) -> Optional[AgentRunState]:
        async with self._lock:
            state = self._runs.get(run_id)
            if state is None or state.tenant_id != tenant_id:
                return None
            return state

    async def reset(self) -> None:
        async with self._lock:
            self._runs.clear()


agent_store = AgentRunStore()


def _build_agent_prompt(state: AgentRunState) -> tuple[str, str]:
    tools_desc = "\n".join(
        f"- {t.name} (approval_required={t.requires_approval}): {t.description}"
        for t in TOOL_REGISTRY.values()
    )
    system_prompt = (
        "You are an enterprise ReAct agent. Solve the user's goal step-by-step using the "
        "available tools. Return strictly valid JSON matching AgentDecision.\n"
        f"Available tools:\n{tools_desc}"
    )
    scratchpad = "\n".join(
        f"Step {s.step}: Thought={s.thought} | Action={s.tool_name}({s.tool_args}) | Observation={s.observation}"
        for s in state.steps
    )
    user_prompt = (
        f"Goal: {state.goal}\n\n"
        f"Previous steps ({len(state.steps)}/{state.max_steps}):\n"
        f"{scratchpad or 'None yet.'}\n\n"
        "Decide your next action."
    )
    return system_prompt, user_prompt


async def run_react_loop(
    llm_client: BaseLLMClient,
    ctx: ToolContext,
    state: AgentRunState,
) -> AgentRunState:
    """Executes bounded ReAct steps until completion, HITL pause, or step budget exhaustion."""
    state.status = "running"

    while len(state.steps) < state.max_steps:
        system_prompt, user_prompt = _build_agent_prompt(state)
        decision, _ = await llm_client.generate_structured(
            prompt=user_prompt,
            response_model=AgentDecision,
            system_prompt=system_prompt,
        )

        if decision.action == "final_answer":
            state.steps.append(
                AgentStepLog(
                    step=len(state.steps) + 1,
                    thought=decision.thought,
                    action="final_answer",
                )
            )
            state.status = "completed"
            state.final_answer = decision.final_answer or ""
            await agent_store.save(state)
            return state

        tool_name = decision.tool_name or ""
        tool = TOOL_REGISTRY.get(tool_name)
        if tool is None:
            state.steps.append(
                AgentStepLog(
                    step=len(state.steps) + 1,
                    thought=decision.thought,
                    action="tool_call",
                    tool_name=tool_name,
                    tool_args=decision.tool_args,
                    observation=f"Error: unknown tool '{tool_name}'.",
                )
            )
            continue

        # HITL Gate: pause before executing high-risk tools
        if tool.requires_approval:
            state.status = "pending_approval"
            state.pending_thought = decision.thought
            state.pending_tool = tool_name
            state.pending_args = decision.tool_args
            await agent_store.save(state)
            return state

        # Execute safe read-only tool
        try:
            observation = await tool.handler(ctx, **decision.tool_args)
        except Exception as exc:
            observation = f"Tool error: {exc}"

        state.steps.append(
            AgentStepLog(
                step=len(state.steps) + 1,
                thought=decision.thought,
                action="tool_call",
                tool_name=tool_name,
                tool_args=decision.tool_args,
                observation=observation,
            )
        )

    state.status = "budget_exhausted"
    state.final_answer = (
        f"Stopped after reaching step budget ({state.max_steps} steps)."
    )
    await agent_store.save(state)
    return state


async def resume_after_approval(
    llm_client: BaseLLMClient,
    ctx: ToolContext,
    state: AgentRunState,
    approved: bool,
) -> AgentRunState:
    """Resumes or rejects a paused HITL agent run."""
    if not approved:
        state.status = "rejected"
        state.final_answer = (
            f"Execution rejected by human reviewer before running '{state.pending_tool}'."
        )
        state.pending_tool = None
        state.pending_args = {}
        state.pending_thought = None
        await agent_store.save(state)
        return state

    tool = TOOL_REGISTRY.get(state.pending_tool or "")
    if tool is None:
        observation = f"Error: unknown pending tool '{state.pending_tool}'."
    else:
        try:
            observation = await tool.handler(ctx, **state.pending_args)
        except Exception as exc:
            observation = f"Tool error: {exc}"

    state.steps.append(
        AgentStepLog(
            step=len(state.steps) + 1,
            thought=state.pending_thought or "Approved by human",
            action="tool_call",
            tool_name=state.pending_tool,
            tool_args=state.pending_args,
            observation=observation,
        )
    )
    state.pending_tool = None
    state.pending_args = {}
    state.pending_thought = None

    return await run_react_loop(llm_client=llm_client, ctx=ctx, state=state)
