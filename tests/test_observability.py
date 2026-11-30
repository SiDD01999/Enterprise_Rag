import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.embedder import MockEmbedder
from app.ingestion.router import get_embedder_dep
from app.observability.tracer import RequestTrace, estimate_cost_usd


# =========================================================================
# 1. Unit Tests: RequestTrace Spans & Cost Estimation
# =========================================================================

def test_request_trace_records_spans_even_on_exception():
    trace = RequestTrace(trace_id="req-test-123")
    with trace.span("step.one"):
        _ = sum(range(100))

    with pytest.raises(RuntimeError):
        with trace.span("step.failing"):
            raise RuntimeError("boom")

    spans = trace.to_dict()
    assert "step.one" in spans
    assert "step.failing" in spans
    assert spans["step.one"] >= 0.0
    assert spans["step.failing"] >= 0.0


def test_estimate_cost_usd_pricing():
    assert estimate_cost_usd("mock-deterministic", 1000, 500) == 0.0
    # gemini-3-flash-preview: $0.10 / 1M input, $0.40 / 1M output
    cost = estimate_cost_usd("gemini-3-flash-preview", 1_000_000, 1_000_000)
    assert cost == 0.5


# =========================================================================
# 2. Integration Tests: X-Request-ID, Spans & Usage Endpoint
# =========================================================================

def test_request_id_propagation_and_trace_headers(client):
    res = client.get("/conversations", headers={"X-Request-ID": "req-custom-abc"})
    assert res.status_code == 200
    assert res.headers.get("X-Request-ID") == "req-custom-abc"
    assert "X-Trace-Duration-Ms" in res.headers

    # Auto-generated when omitted
    res2 = client.get("/conversations")
    assert res2.headers.get("X-Request-ID", "").startswith("req-")


def test_rag_chat_emits_spans_and_updates_usage(client):
    client.post(
        "/ingest",
        json={"title": "SLA Doc", "text": "Our enterprise SLA guarantees 99.9% uptime."},
    )

    res = client.post(
        "/rag/chat",
        json={"question": "What is the uptime SLA?"},
        headers={"X-Request-ID": "req-rag-trace-1"},
    )
    assert res.status_code == 200
    body = res.json()

    assert body["trace_id"] == "req-rag-trace-1"
    spans = body["spans_ms"]
    for expected_span in (
        "guardrail.input",
        "retrieval.embed",
        "retrieval.vector",
        "retrieval.bm25",
        "generation.llm",
        "guardrail.output",
    ):
        assert expected_span in spans
        assert spans[expected_span] >= 0.0

    # Verify /observability/usage reflects this request
    usage_res = client.get("/observability/usage")
    assert usage_res.status_code == 200
    usage = usage_res.json()
    assert usage["total_requests"] == 1
    assert usage["total_tokens"] == 25
    assert usage["last_trace_id"] == "req-rag-trace-1"


def test_observability_usage_is_tenant_isolated(mock_llm):
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()
    tenant_a = {"X-API-Key": "dev-key-123"}
    tenant_b = {"X-API-Key": "enterprise-key-999"}

    with TestClient(app) as raw_client:
        raw_client.post("/rag/chat", json={"question": "Any docs?"}, headers=tenant_a)
        usage_a = raw_client.get("/observability/usage", headers=tenant_a).json()
        usage_b = raw_client.get("/observability/usage", headers=tenant_b).json()

        assert usage_a["total_requests"] == 1
        assert usage_b["total_requests"] == 0
