import json
import pytest
from app.generation.llm_client import LLMTimeoutError, LLMClientError, StructuredOutputError
from app.generation.prompt_builder import PromptTemplate, PromptTemplateError


# =========================================================================
# 1. Standard POST /chat Tests
# =========================================================================

def test_chat_success(client, mock_llm):
    """Verifies successful chat response, latency, and token metrics with mock LLM."""
    response = client.post("/chat", json={"message": "What is AI engineering?"})
    assert response.status_code == 200
    data = response.json()
    assert data["response"] == "Mocked LLM test answer"
    assert data["model"] == "mock-deterministic"
    assert data["tokens"]["total_tokens"] == 25
    assert mock_llm.call_count == 1
    assert mock_llm.last_prompt == "What is AI engineering?"


def test_chat_validation_error(client):
    """Verifies that an empty message is rejected with HTTP 422 before LLM invocation."""
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_timeout_504(client, mock_llm):
    """Verifies that provider timeout returns HTTP 504 with structured error."""
    mock_llm.raise_on_generate = LLMTimeoutError("Mock provider request timed out after 5.0s")
    response = client.post("/chat", json={"message": "Will time out"})
    assert response.status_code == 504
    body = response.json()
    assert body["error"] == "LLM_TIMEOUT"
    assert "timed out" in body["detail"]


def test_chat_provider_error_502(client, mock_llm):
    """Verifies that upstream 5xx/network errors return HTTP 502 with structured error."""
    mock_llm.raise_on_generate = LLMClientError("Provider 503 Service Unavailable")
    response = client.post("/chat", json={"message": "Will fail"})
    assert response.status_code == 502
    body = response.json()
    assert body["error"] == "LLM_PROVIDER_ERROR"
    assert "503" in body["detail"]


# =========================================================================
# 2. Streaming POST /chat/stream Tests
# =========================================================================

def test_chat_stream_success(client, mock_llm):
    """Verifies that /chat/stream yields SSE token chunks and terminates with a done event."""
    mock_llm.stream_chunks = ["Chunk1 ", "Chunk2 ", "Chunk3"]

    with client.stream("POST", "/chat/stream", json={"message": "Stream this"}) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        events = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        assert len(events) == 4  # 3 tokens + 1 done event
        tokens = [e["token"] for e in events if e.get("event") == "token"]
        assert tokens == ["Chunk1 ", "Chunk2 ", "Chunk3"]
        assert events[-1]["event"] == "done"
        assert "latency_ms" in events[-1]


def test_chat_stream_error_handling(client, mock_llm):
    """Verifies that errors encountered mid-stream emit an SSE error event."""
    mock_llm.raise_on_stream = LLMTimeoutError("Stream read timeout")
    with client.stream("POST", "/chat/stream", json={"message": "Stream error"}) as response:
        assert response.status_code == 200
        events = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        assert len(events) == 1
        assert events[0]["event"] == "error"
        assert events[0]["error"] == "LLM_TIMEOUT"


# =========================================================================
# 3. Validated Structured Output POST /chat/structured Tests
# =========================================================================

def test_chat_structured_success(client, mock_llm):
    """Verifies that /chat/structured extracts and validates data conforming to schema."""
    payload = {
        "text": "The service was fast and responsive!",
        "domain": "Customer Support"
    }
    response = client.post("/chat/structured", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "data" in data
    assert data["data"]["sentiment"] == "positive"
    assert data["data"]["confidence_score"] == 0.98
    assert "summary" in data["data"]
    assert len(data["data"]["key_points"]) == 2


def test_chat_structured_validation_failure_502(client, mock_llm):
    """Verifies that schema validation corruption returns HTTP 502 with error details."""
    mock_llm.raise_on_structured = StructuredOutputError(
        "Invalid schema payload", raw_output="{'corrupt': 'data'}"
    )
    response = client.post("/chat/structured", json={"text": "Any text", "domain": "General"})
    assert response.status_code == 502
    body = response.json()
    assert body["error"] == "SCHEMA_VALIDATION_ERROR"
    assert "corrupt" in body["detail"]


# =========================================================================
# 4. Prompt Template Unit Tests
# =========================================================================

def test_prompt_template_variable_validation():
    """Verifies that PromptTemplate accurately validates required variables."""
    template = PromptTemplate(
        user_template="Hello {name}, your code is {code}.",
        system_template="System role: {role}",
    )

    # Missing variable should raise PromptTemplateError
    with pytest.raises(PromptTemplateError) as exc_info:
        template.format(name="Alice")
    assert "code" in str(exc_info.value)
    assert "role" in str(exc_info.value)

    # All provided variables should format cleanly
    system, user = template.format(name="Alice", code="1234", role="Admin")
    assert system == "System role: Admin"
    assert user == "Hello Alice, your code is 1234."
