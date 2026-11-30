from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.embedder import MockEmbedder
from app.ingestion.router import get_embedder_dep
from scripts.load_test import compute_percentile, summarize_latencies


def test_rag_chat_cache_hit_and_invalidation(client, mock_llm):
    """Verifies repeat queries hit TTL cache ($0 LLM calls) and new ingest invalidates it."""
    client.post(
        "/ingest",
        json={"title": "Refund Policy v1", "text": "Refunds are allowed within 14 days."},
    )

    # 1st call -> Cache miss (calls LLM once)
    r1 = client.post("/rag/chat", json={"question": "What is the refund window?"})
    assert r1.status_code == 200
    assert r1.json()["cache_hit"] is False
    assert mock_llm.call_count == 1

    # 2nd identical call -> Cache hit (LLM NOT called again)
    r2 = client.post("/rag/chat", json={"question": "  what is the   refund window? "})
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True
    assert "cache_hit" in r2.json()["guardrail_flags"]
    assert r2.json()["estimated_cost_usd"] == 0.0
    assert mock_llm.call_count == 1

    # New document ingested -> invalidates this tenant's cache!
    client.post(
        "/ingest",
        json={"title": "Refund Policy v2", "text": "Refunds are now allowed within 30 days."},
    )

    # 3rd call -> Cache miss again (sees new doc, calls LLM)
    r3 = client.post("/rag/chat", json={"question": "What is the refund window?"})
    assert r3.status_code == 200
    assert r3.json()["cache_hit"] is False
    assert mock_llm.call_count == 2


def test_cache_isolated_across_rbac_roles(mock_llm):
    """Admin caching a confidential query MUST NOT serve confidential answer to Viewer."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()
    admin_headers = {"X-API-Key": "enterprise-key-999"}
    viewer_headers = {"X-API-Key": "enterprise-viewer-key"}

    with TestClient(app) as raw_client:
        raw_client.post(
            "/ingest",
            json={
                "title": "Exec Pay",
                "access_level": "confidential",
                "text": "CEO compensation package is 9500000 USD.",
            },
            headers=admin_headers,
        )

        # Admin asks -> gets confidential source & caches under admin's allowed_access_levels
        a_res = raw_client.post(
            "/rag/chat",
            json={"question": "What is CEO compensation?"},
            headers=admin_headers,
        )
        assert a_res.status_code == 200
        assert len(a_res.json()["sources"]) == 1

        # Viewer asks exact same question -> MUST NOT hit Admin's cache!
        v_res = raw_client.post(
            "/rag/chat",
            json={"question": "What is CEO compensation?"},
            headers=viewer_headers,
        )
        assert v_res.status_code == 200
        assert v_res.json()["cache_hit"] is False
        assert v_res.json()["sources"] == []
        assert v_res.json()["answer"] == "Information not available in context."


def test_async_ingestion_queue_202_and_idor(mock_llm):
    """Verifies POST /ingest/async returns 202, completes in background, and enforces IDOR."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()
    tenant_a = {"X-API-Key": "dev-key-123"}
    tenant_b = {"X-API-Key": "enterprise-key-999"}

    with TestClient(app) as raw_client:
        res = raw_client.post(
            "/ingest/async",
            json={
                "title": "Async Large Doc",
                "text": "Asynchronous background ingestion prevents HTTP 504 timeouts. " * 10,
            },
            headers=tenant_a,
        )
        assert res.status_code == 202
        job = res.json()
        job_id = job["job_id"]
        assert job["status"] == "queued"

        # Poll job status -> background task completed it
        status_res = raw_client.get(f"/ingest/jobs/{job_id}", headers=tenant_a)
        assert status_res.status_code == 200
        status_data = status_res.json()
        assert status_data["status"] == "completed"
        assert status_data["document_id"] is not None
        assert status_data["total_chunks"] >= 1

        # Tenant B cannot view Tenant A's job -> 404
        idor_res = raw_client.get(f"/ingest/jobs/{job_id}", headers=tenant_b)
        assert idor_res.status_code == 404


def test_percentile_profiler_math():
    """Verifies p50/p95/p99 calculation exposes tail latency that averages hide."""
    latencies = [100.0] * 95 + [10000.0] * 5
    summary = summarize_latencies(latencies, total_wall_s=10.0)
    assert summary["p50_ms"] == 100.0
    assert summary["p95_ms"] == 100.0
    assert summary["p99_ms"] == 10000.0
    assert compute_percentile([], 95) == 0.0
