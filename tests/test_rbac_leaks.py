from fastapi.testclient import TestClient

from app.main import app
from app.ingestion.embedder import MockEmbedder
from app.ingestion.router import get_embedder_dep

ADMIN_HEADERS = {"X-API-Key": "enterprise-key-999"}      # enterprise_corp, role=admin
MEMBER_HEADERS = {"X-API-Key": "enterprise-member-key"}  # enterprise_corp, role=member
VIEWER_HEADERS = {"X-API-Key": "enterprise-viewer-key"}  # enterprise_corp, role=viewer


def _seed_three_tier_docs(raw_client: TestClient):
    """Ingests public, internal, and confidential docs under the same tenant (enterprise_corp)."""
    r_pub = raw_client.post(
        "/ingest",
        json={
            "title": "Public Holiday Policy",
            "access_level": "public",
            "text": "Company policy: all employees get 20 paid holidays per year. SECRET_TOKEN_SHARED.",
        },
        headers=ADMIN_HEADERS,
    )
    r_int = raw_client.post(
        "/ingest",
        json={
            "title": "Internal Engineering Runbook",
            "access_level": "internal",
            "text": "Internal deployment runbook: restart worker pods via kubectl. SECRET_TOKEN_SHARED.",
        },
        headers=ADMIN_HEADERS,
    )
    r_conf = raw_client.post(
        "/ingest",
        json={
            "title": "Executive Compensation 2026",
            "access_level": "confidential",
            "text": "Confidential CEO salary is $9,500,000 bonus package. SECRET_TOKEN_SHARED.",
        },
        headers=ADMIN_HEADERS,
    )
    assert r_pub.status_code == 200
    assert r_int.status_code == 200
    assert r_conf.status_code == 200
    return (
        r_pub.json()["document_id"],
        r_int.json()["document_id"],
        r_conf.json()["document_id"],
    )


def test_rbac_retrieval_leak_prevention(mock_llm):
    """Verifies viewer only sees public, member sees public+internal, admin sees all."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()

    with TestClient(app) as raw_client:
        _seed_three_tier_docs(raw_client)

        # 1. Viewer queries for confidential keyword -> MUST NOT leak confidential or internal
        v_res = raw_client.post(
            "/retrieve",
            json={"query": "CEO salary 9,500,000 SECRET_TOKEN_SHARED", "top_k": 10},
            headers=VIEWER_HEADERS,
        )
        assert v_res.status_code == 200
        v_titles = {r["document_title"] for r in v_res.json()["results"]}
        assert v_titles == {"Public Holiday Policy"}

        # 2. Member queries -> sees public + internal, NEVER confidential
        m_res = raw_client.post(
            "/retrieve",
            json={"query": "SECRET_TOKEN_SHARED", "top_k": 10},
            headers=MEMBER_HEADERS,
        )
        assert m_res.status_code == 200
        m_titles = {r["document_title"] for r in m_res.json()["results"]}
        assert m_titles == {"Public Holiday Policy", "Internal Engineering Runbook"}

        # 3. Admin queries -> sees all 3
        a_res = raw_client.post(
            "/retrieve",
            json={"query": "SECRET_TOKEN_SHARED", "top_k": 10},
            headers=ADMIN_HEADERS,
        )
        assert a_res.status_code == 200
        a_titles = {r["document_title"] for r in a_res.json()["results"]}
        assert a_titles == {
            "Public Holiday Policy",
            "Internal Engineering Runbook",
            "Executive Compensation 2026",
        }


def test_rbac_rag_chat_never_injects_confidential_context(mock_llm):
    """Verifies /rag/chat prompt never contains confidential text when called by a viewer."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()

    with TestClient(app) as raw_client:
        _seed_three_tier_docs(raw_client)

        res = raw_client.post(
            "/rag/chat",
            json={"question": "What is the CEO salary?", "top_k": 5},
            headers=VIEWER_HEADERS,
        )
        assert res.status_code == 200
        assert "$9,500,000" not in mock_llm.last_prompt
        assert "Confidential" not in mock_llm.last_prompt
        for src in res.json()["sources"]:
            assert src["document_title"] == "Public Holiday Policy"


def test_rbac_document_listing_and_ingest_guards(mock_llm):
    """Verifies viewer cannot list/read confidential docs (404) or ingest above role (403)."""
    app.dependency_overrides[get_embedder_dep] = lambda: MockEmbedder()

    with TestClient(app) as raw_client:
        pub_id, int_id, conf_id = _seed_three_tier_docs(raw_client)

        # Viewer listing /ingest/documents only sees public
        list_res = raw_client.get("/ingest/documents", headers=VIEWER_HEADERS)
        assert list_res.status_code == 200
        assert [d["id"] for d in list_res.json()] == [pub_id]

        # Viewer fetching confidential chunks gets 404
        chunk_res = raw_client.get(f"/ingest/documents/{conf_id}/chunks", headers=VIEWER_HEADERS)
        assert chunk_res.status_code == 404

        # Viewer trying to ingest a confidential doc gets 403
        bad_ingest = raw_client.post(
            "/ingest",
            json={
                "title": "Unauthorized Upload",
                "access_level": "confidential",
                "text": "Viewer should not be allowed to tag docs as confidential.",
            },
            headers=VIEWER_HEADERS,
        )
        assert bad_ingest.status_code == 403
        assert bad_ingest.json()["error"] == "FORBIDDEN_ACCESS_LEVEL"
