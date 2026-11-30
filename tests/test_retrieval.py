from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.embedder import MockEmbedder
from app.ingestion.router import get_embedder_dep
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.keyword_search import compute_bm25_scores, tokenize
from app.retrieval.vector_search import ScoredChunk, cosine_similarity


# =========================================================================
# 1. Unit Tests: Cosine Similarity, BM25, and RRF
# =========================================================================

def test_cosine_similarity_math():
    assert round(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 6) == 1.0
    assert round(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 6) == 0.0
    assert cosine_similarity([], [1.0]) == 0.0


def test_bm25_rewards_rare_exact_codes():
    """BM25 must rank the chunk containing the exact error code ERR_AUTH_4019 highest."""
    docs = [
        tokenize("General authentication error troubleshooting guide for login issues."),
        tokenize("To resolve ERR_AUTH_4019, rotate the expired signing secret."),
        tokenize("Authentication tokens are validated on every API request."),
    ]
    query = tokenize("How do I fix ERR_AUTH_4019?")
    scores = compute_bm25_scores(query, docs)

    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_reciprocal_rank_fusion_promotes_overlap():
    """A chunk ranked #2 in both retrievers should beat a chunk ranked #1 in only one."""
    c1 = ScoredChunk("id1", "d1", "Doc 1", 0, "Only vector", 0.99)
    c2 = ScoredChunk("id2", "d1", "Doc 1", 1, "Both vector and keyword", 0.85)
    c3 = ScoredChunk("id3", "d1", "Doc 1", 2, "Only keyword", 15.0)

    fused = reciprocal_rank_fusion(
        vector_results=[c1, c2],
        keyword_results=[c3, c2],
        k=60,
        top_k=3,
    )
    assert fused[0].chunk_id == "id2"
    assert fused[0].vector_rank == 2
    assert fused[0].keyword_rank == 2


# =========================================================================
# 2. Integration Tests: POST /retrieve & POST /rag/chat
# =========================================================================

def test_retrieve_hybrid_search(client):
    """Verifies /retrieve finds exact-match chunks via hybrid search + RRF."""
    client.post(
        "/ingest",
        json={
            "title": "Auth Runbook",
            "text": "Error ERR_AUTH_4019 means the tenant API key has expired. Rotate it immediately.",
        },
    )
    client.post(
        "/ingest",
        json={
            "title": "Billing FAQ",
            "text": "Invoices are generated on the first day of every billing cycle.",
        },
    )

    res = client.post("/retrieve", json={"query": "ERR_AUTH_4019", "top_k": 2})
    assert res.status_code == 200
    data = res.json()
    assert data["total_results"] == 2
    assert "ERR_AUTH_4019" in data["results"][0]["text"]
    assert data["results"][0]["keyword_rank"] == 1


def test_rag_chat_grounded_answer(client, mock_llm):
    """Verifies /rag/chat retrieves chunks and injects them into the LLM prompt."""
    client.post(
        "/ingest",
        json={
            "title": "Return Policy",
            "text": "Customers can return unopened hardware within 30 days for a full refund.",
        },
    )

    res = client.post("/rag/chat", json={"question": "What is the return window?", "top_k": 3})
    assert res.status_code == 200
    data = res.json()

    assert data["answer"] == "Mocked LLM test answer"
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_title"] == "Return Policy"
    assert "30 days" in mock_llm.last_prompt
    assert "What is the return window?" in mock_llm.last_prompt


def test_retrieve_cross_tenant_isolation(mock_llm):
    """Verifies Tenant B cannot retrieve chunks ingested by Tenant A."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()
    tenant_a = {"X-API-Key": "dev-key-123"}
    tenant_b = {"X-API-Key": "enterprise-key-999"}

    with TestClient(app) as raw_client:
        ingest_res = raw_client.post(
            "/ingest",
            json={
                "title": "Tenant A Secret",
                "text": "Project Apollo launch date is SECRET_CODE_991.",
            },
            headers=tenant_a,
        )
        assert ingest_res.status_code == 200

        # Tenant B searches for Tenant A's exact secret code -> must get 0 results
        ret_res = raw_client.post(
            "/retrieve",
            json={"query": "SECRET_CODE_991", "top_k": 5},
            headers=tenant_b,
        )
        assert ret_res.status_code == 200
        assert ret_res.json()["total_results"] == 0
        assert ret_res.json()["results"] == []
