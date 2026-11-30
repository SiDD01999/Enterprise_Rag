from fastapi.testclient import TestClient
from app.main import app


def test_create_and_continue_conversation(client, mock_llm):
    """Verifies that POST /chat creates a conversation and passes history on follow-up turns."""
    # Turn 1: No conversation_id provided -> creates a new one
    res1 = client.post("/chat", json={"message": "My name is Alice."})
    assert res1.status_code == 200
    data1 = res1.json()
    conv_id = data1["conversation_id"]
    assert conv_id is not None
    assert mock_llm.last_history == []

    # Turn 2: Follow-up using returned conversation_id
    res2 = client.post(
        "/chat",
        json={"message": "What is my name?", "conversation_id": conv_id},
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["conversation_id"] == conv_id

    # Verify the LLM received the previous user + assistant turns as history
    assert len(mock_llm.last_history) == 2
    assert mock_llm.last_history[0] == {"role": "user", "content": "My name is Alice."}
    assert mock_llm.last_history[1] == {"role": "assistant", "content": "Mocked LLM test answer"}


def test_list_and_get_conversation_details(client):
    """Verifies GET /conversations and GET /conversations/{id} retrieval."""
    res1 = client.post("/chat", json={"message": "Hello DB persistence!"})
    conv_id = res1.json()["conversation_id"]

    # List conversations
    list_res = client.get("/conversations")
    assert list_res.status_code == 200
    convs = list_res.json()
    assert len(convs) == 1
    assert convs[0]["id"] == conv_id

    # Get detailed history
    detail_res = client.get(f"/conversations/{conv_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["id"] == conv_id
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][1]["role"] == "assistant"


def test_cross_tenant_conversation_isolation(mock_llm):
    """Verifies Tenant B cannot read or append to Tenant A's conversation (IDOR defense)."""
    tenant_a_headers = {"X-API-Key": "dev-key-123"}
    tenant_b_headers = {"X-API-Key": "enterprise-key-999"}

    with TestClient(app) as raw_client:
        # Tenant A creates a conversation
        res_a = raw_client.post(
            "/chat",
            json={"message": "Tenant A secret message"},
            headers=tenant_a_headers,
        )
        assert res_a.status_code == 200
        conv_a_id = res_a.json()["conversation_id"]

        # Tenant B attempts to read Tenant A's conversation -> Must get 404
        res_b_get = raw_client.get(
            f"/conversations/{conv_a_id}",
            headers=tenant_b_headers,
        )
        assert res_b_get.status_code == 404
        assert res_b_get.json()["error"] == "CONVERSATION_NOT_FOUND"

        # Tenant B attempts to append to Tenant A's conversation -> Must get 404
        res_b_post = raw_client.post(
            "/chat",
            json={"message": "Hijack attempt", "conversation_id": conv_a_id},
            headers=tenant_b_headers,
        )
        assert res_b_post.status_code == 404
        assert res_b_post.json()["error"] == "CONVERSATION_NOT_FOUND"
