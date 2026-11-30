from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.embedder import MockEmbedder
from app.ingestion.router import get_embedder_dep


def test_agent_react_search_and_answer(client, mock_llm):
    """Verifies multi-step ReAct loop: search_docs -> observe -> final_answer."""
    client.post(
        "/ingest",
        json={
            "title": "Auth Runbook",
            "text": "Error ERR_AUTH_4019 means rotate the tenant signing secret immediately.",
        },
    )

    mock_llm.structured_responses = [
        {
            "thought": "I should search the docs for ERR_AUTH_4019.",
            "action": "tool_call",
            "tool_name": "search_docs",
            "tool_args": {"query": "ERR_AUTH_4019", "top_k": 2},
        },
        {
            "thought": "I found the answer in Auth Runbook.",
            "action": "final_answer",
            "final_answer": "Rotate the tenant signing secret immediately.",
        },
    ]

    res = client.post("/agent/run", json={"goal": "How do I fix ERR_AUTH_4019?", "max_steps": 5})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert data["steps_executed"] == 2
    assert "ERR_AUTH_4019" in data["steps"][0]["observation"]
    assert "Rotate the tenant signing secret" in data["final_answer"]


def test_agent_step_budget_prevents_infinite_loop(client, mock_llm):
    """Verifies hard step budget stops an endlessly looping agent."""
    mock_llm.structured_responses = [
        {
            "thought": "Let me search again.",
            "action": "tool_call",
            "tool_name": "get_usage_stats",
            "tool_args": {},
        },
        {
            "thought": "Let me search one more time.",
            "action": "tool_call",
            "tool_name": "get_usage_stats",
            "tool_args": {},
        },
        {
            "thought": "Should never reach step 3.",
            "action": "final_answer",
            "final_answer": "Unreachable",
        },
    ]

    res = client.post("/agent/run", json={"goal": "Check usage", "max_steps": 2})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "budget_exhausted"
    assert data["steps_executed"] == 2


def test_agent_hitl_pause_and_approve(client, mock_llm):
    """Verifies high-risk tool pauses for HITL approval and resumes on approval."""
    mock_llm.structured_responses = [
        {
            "thought": "User wants a P1 ticket opened.",
            "action": "tool_call",
            "tool_name": "create_support_ticket",
            "tool_args": {"title": "Auth outage", "priority": "P1"},
        },
        {
            "thought": "Ticket was created after approval.",
            "action": "final_answer",
            "final_answer": "Your P1 ticket has been created.",
        },
    ]

    # 1. Run pauses at create_support_ticket
    run_res = client.post(
        "/agent/run",
        json={"goal": "Open a P1 ticket for auth outage", "max_steps": 5},
    )
    assert run_res.status_code == 200
    run_data = run_res.json()
    assert run_data["status"] == "pending_approval"
    assert run_data["pending_tool"] == "create_support_ticket"
    run_id = run_data["run_id"]

    # 2. Human approves -> tool executes and agent completes
    app_res = client.post(f"/agent/approve/{run_id}", json={"approved": True})
    assert app_res.status_code == 200
    app_data = app_res.json()
    assert app_data["status"] == "completed"
    assert "Created ticket TKT-" in app_data["steps"][0]["observation"]
    assert app_data["final_answer"] == "Your P1 ticket has been created."


def test_agent_hitl_reject_and_cross_tenant_idor(mock_llm):
    """Verifies human rejection stops execution and Tenant B cannot approve Tenant A's run."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()
    tenant_a = {"X-API-Key": "dev-key-123"}
    tenant_b = {"X-API-Key": "enterprise-key-999"}

    mock_llm.structured_responses = [
        {
            "thought": "Need approval for ticket.",
            "action": "tool_call",
            "tool_name": "create_support_ticket",
            "tool_args": {"title": "Billing issue", "priority": "P2"},
        }
    ]

    with TestClient(app) as raw_client:
        run_res = raw_client.post(
            "/agent/run",
            json={"goal": "Open billing ticket"},
            headers=tenant_a,
        )
        run_id = run_res.json()["run_id"]

        # Tenant B tries to approve Tenant A's run -> 404 IDOR block
        idor_res = raw_client.post(
            f"/agent/approve/{run_id}",
            json={"approved": True},
            headers=tenant_b,
        )
        assert idor_res.status_code == 404

        # Tenant A rejects -> status="rejected"
        rej_res = raw_client.post(
            f"/agent/approve/{run_id}",
            json={"approved": False},
            headers=tenant_a,
        )
        assert rej_res.status_code == 200
        assert rej_res.json()["status"] == "rejected"
