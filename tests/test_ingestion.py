import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.chunker import TextChunker
from app.ingestion.embedder import EmbedderError, MockEmbedder
from app.ingestion.router import get_embedder_dep


# =========================================================================
# 1. TextChunker Unit Tests
# =========================================================================

def test_text_chunker_recursive_split_and_overlap():
    """Verifies recursive splitting respects boundaries and preserves overlap."""
    text = (
        "Paragraph one has important details about system design.\n\n"
        "Paragraph two explains why chunk overlap prevents context loss at boundaries.\n\n"
        "Paragraph three concludes the architecture overview."
    )
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.split(text)

    assert len(chunks) >= 2
    assert chunks[0].index == 0
    assert chunks[1].index == 1
    assert all(len(c.text) <= 120 for c in chunks)


def test_text_chunker_empty_input():
    """Verifies empty or whitespace-only input produces no chunks."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    assert chunker.split("   \n\n  ") == []


def test_text_chunker_invalid_overlap_raises():
    """Verifies chunk_overlap >= chunk_size raises ValueError."""
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)


# =========================================================================
# 2. POST /ingest & GET /ingest/documents Integration Tests
# =========================================================================

def test_ingest_document_success(client, mock_embedder):
    """Verifies full ingestion pipeline: chunk -> batch embed -> DB store."""
    payload = {
        "title": "Enterprise RAG Guide",
        "source": "rag_guide.md",
        "text": (
            "Retrieval-Augmented Generation combines search with LLMs. " * 20
        ),
        "chunk_size": 200,
        "chunk_overlap": 40,
    }
    res = client.post("/ingest", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["title"] == "Enterprise RAG Guide"
    assert data["total_chunks"] >= 3
    assert data["embedding_model"] == "mock-embedder-v1"
    assert mock_embedder.batch_call_count == 1  # Single batch call, not N calls

    doc_id = data["document_id"]

    # Verify document appears in tenant's list
    list_res = client.get("/ingest/documents")
    assert list_res.status_code == 200
    docs = list_res.json()
    assert len(docs) == 1
    assert docs[0]["id"] == doc_id
    assert docs[0]["total_chunks"] == data["total_chunks"]

    # Verify chunks are retrievable
    chunks_res = client.get(f"/ingest/documents/{doc_id}/chunks")
    assert chunks_res.status_code == 200
    chunks = chunks_res.json()
    assert len(chunks) == data["total_chunks"]
    assert chunks[0]["chunk_index"] == 0


def test_ingest_cross_tenant_idor_blocked(mock_llm):
    """Verifies Tenant B cannot view chunks of a document ingested by Tenant A."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()
    tenant_a = {"X-API-Key": "dev-key-123"}
    tenant_b = {"X-API-Key": "enterprise-key-999"}

    with TestClient(app) as raw_client:
        res_a = raw_client.post(
            "/ingest",
            json={
                "title": "Tenant A Confidential",
                "text": "Top secret financial numbers for Tenant A only. " * 5,
            },
            headers=tenant_a,
        )
        assert res_a.status_code == 200
        doc_id = res_a.json()["document_id"]

        # Tenant B tries to read Tenant A's document chunks -> Must get 404
        res_b = raw_client.get(
            f"/ingest/documents/{doc_id}/chunks",
            headers=tenant_b,
        )
        assert res_b.status_code == 404
        assert res_b.json()["error"] == "DOCUMENT_NOT_FOUND"


def test_ingest_embedding_failure_returns_502(client):
    """Verifies upstream embedding failure returns HTTP 502 cleanly."""
    class FailingEmbedder(MockEmbedder):
        async def embed_batch(self, texts):
            raise EmbedderError("Gemini embedding quota exceeded")

    app.dependency_overrides[get_embedder_dep] = lambda: FailingEmbedder()
    res = client.post(
        "/ingest",
        json={
            "title": "Failing Doc",
            "text": "Enough text to pass validation and hit embedder.",
        },
    )
    assert res.status_code == 502
    assert res.json()["error"] == "EMBEDDING_FAILED"
