from fastapi.testclient import TestClient
from app.main import app


def test_missing_api_key_401(mock_llm):
    """Verifies that requests without X-API-Key header are rejected with 401."""
    with TestClient(app) as raw_client:
        res = raw_client.post("/chat", json={"message": "Hello"})
        assert res.status_code == 401
        data = res.json()
        assert data["error"] == "UNAUTHORIZED"
        assert "Missing API Key" in data["detail"]


def test_invalid_api_key_401(mock_llm):
    """Verifies that invalid API keys are rejected with 401 using constant-time check."""
    with TestClient(app) as raw_client:
        res = raw_client.post(
            "/chat",
            json={"message": "Hello"},
            headers={"X-API-Key": "fake-invalid-key-xyz"},
        )
        assert res.status_code == 401
        data = res.json()
        assert data["error"] == "UNAUTHORIZED"
        assert "Invalid API Key" in data["detail"]


def test_valid_dev_key_200(mock_llm):
    """Verifies that a valid provisioned API key succeeds with 200."""
    with TestClient(app) as raw_client:
        res = raw_client.post(
            "/chat",
            json={"message": "Hello authenticated user"},
            headers={"X-API-Key": "dev-key-123"},
        )
        assert res.status_code == 200
        assert res.json()["response"] == "Mocked LLM test answer"


def test_rate_limit_exceeded_429(mock_llm):
    """Verifies that exceeding the tenant limit returns 429 with Retry-After header."""
    # dev-key-123 has a limit of 5 requests per minute
    dev_headers = {"X-API-Key": "dev-key-123"}

    with TestClient(app) as raw_client:
        # First 5 requests should pass
        for i in range(5):
            res = raw_client.post("/chat", json={"message": f"Req {i}"}, headers=dev_headers)
            assert res.status_code == 200, f"Request {i+1} failed unexpectedly"

        # 6th request must be rejected with 429 Too Many Requests
        blocked_res = raw_client.post("/chat", json={"message": "Req 6"}, headers=dev_headers)
        assert blocked_res.status_code == 429
        body = blocked_res.json()
        assert body["error"] == "RATE_LIMIT_EXCEEDED"
        assert "Rate limit exceeded" in body["detail"]
        assert "Retry-After" in blocked_res.headers
        assert int(blocked_res.headers["Retry-After"]) >= 1


def test_tenant_tier_isolation(mock_llm):
    """Verifies that exhausting one tenant's limit does not affect other tenants."""
    dev_headers = {"X-API-Key": "dev-key-123"}             # Limit: 5
    enterprise_headers = {"X-API-Key": "enterprise-key-999"} # Limit: 60

    with TestClient(app) as raw_client:
        # Exhaust dev tenant's quota
        for i in range(5):
            raw_client.post("/chat", json={"message": f"Dev {i}"}, headers=dev_headers)

        dev_blocked = raw_client.post("/chat", json={"message": "Dev 6"}, headers=dev_headers)
        assert dev_blocked.status_code == 429

        # Enterprise tenant should continue unaffected (Noisy Neighbor protection)
        ent_res = raw_client.post("/chat", json={"message": "Enterprise req"}, headers=enterprise_headers)
        assert ent_res.status_code == 200
