import app.main as main_module


def test_health_liveness_probe(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "alive"
    assert "version" in data


def test_ready_probe_success(client):
    res = client.get("/ready")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ready"
    assert data["database"] == "ok"
    assert data["llm_client"] == "ConfigurableMockLLM"


def test_ready_probe_503_when_llm_uninitialized(client):
    main_module.llm_client = None
    res = client.get("/ready")
    assert res.status_code == 503
    assert res.json()["status"] == "not_ready"
