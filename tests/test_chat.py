import json
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import SentimentAnalysisModel
import app.services.llm_client as client_module


def run_tests():
    print("==================================================")
    print(" RUNNING ENTERPRISE SUITE: STAGE 1 + EXTENSIONS")
    print("==================================================")

    with TestClient(app, headers={"X-API-Key": "dev-key-123"}) as client:
        # ----------------------------------------------------
        # 1. Standard POST /chat Test
        # ----------------------------------------------------
        print("\n[TEST 1] Testing standard POST /chat endpoint...")
        res = client.post("/chat", json={"message": "Respond with 'PONG'."})
        print(f"Status: {res.status_code}, Body: {res.json()}")
        assert res.status_code == 200
        assert "response" in res.json()
        assert "tokens" in res.json()
        print("-> [TEST 1 PASSED]: Standard chat verified.")

        # ----------------------------------------------------
        # 2. Input Validation (422)
        # ----------------------------------------------------
        print("\n[TEST 2] Testing input validation (empty message)...")
        res_empty = client.post("/chat", json={"message": ""})
        assert res_empty.status_code == 422
        print("-> [TEST 2 PASSED]: Pydantic 422 validation verified.")

        # ----------------------------------------------------
        # 3. Streaming SSE Endpoint POST /chat/stream
        # ----------------------------------------------------
        print("\n[TEST 3] Testing SSE streaming POST /chat/stream...")
        with client.stream("POST", "/chat/stream", json={"message": "Count from 1 to 3"}) as stream_res:
            assert stream_res.status_code == 200
            assert "text/event-stream" in stream_res.headers.get("content-type", "")
            events = []
            for line in stream_res.iter_lines():
                if line.startswith("data: "):
                    payload = json.loads(line[6:])
                    events.append(payload)

            print(f"Received {len(events)} SSE events: First={events[0]}, Last={events[-1]}")
            assert len(events) >= 1
            has_token = any(e.get("event") == "token" for e in events)
            has_done = any(e.get("event") == "done" for e in events)
            assert has_token, "Stream should contain token events"
            assert has_done, "Stream should end with done event"
        print("-> [TEST 3 PASSED]: SSE streaming protocol verified.")

        # ----------------------------------------------------
        # 4. Validated Structured Output POST /chat/structured
        # ----------------------------------------------------
        print("\n[TEST 4] Testing validated structured output POST /chat/structured...")
        structured_req = {
            "text": "The checkout system crashed twice and charged me double. Absolutely unacceptable experience!",
            "domain": "E-Commerce Checkout"
        }
        res_struct = client.post("/chat/structured", json=structured_req)
        print(f"Status: {res_struct.status_code}")
        print(f"Body: {json.dumps(res_struct.json(), indent=2)}")
        assert res_struct.status_code == 200
        body = res_struct.json()
        assert "data" in body
        data = body["data"]
        # Verify strict Pydantic model contract
        assert data["sentiment"] in ["positive", "negative", "neutral"]
        assert 0.0 <= data["confidence_score"] <= 1.0
        assert len(data["summary"]) > 0
        assert isinstance(data["key_points"], list)
        print("-> [TEST 4 PASSED]: Schema enforcement and runtime validation verified.")

        # ----------------------------------------------------
        # 5. Schema Validation Failure Handling (502)
        # ----------------------------------------------------
        print("\n[TEST 5] Testing structured validation failure handling...")
        class BadSchemaClient(client_module.BaseLLMClient):
            async def generate(self, prompt, system_prompt=None):
                return client_module.LLMResult("mock", 1, 1, 2, "mock")
            async def generate_stream(self, prompt, system_prompt=None):
                yield "mock"
            async def generate_structured(self, prompt, response_model, system_prompt=None):
                raise client_module.StructuredOutputError(
                    "Invalid JSON returned by LLM", raw_output="Malformed {invalid_json}"
                )

        import app.main as main_mod
        orig = main_mod.llm_client
        main_mod.llm_client = BadSchemaClient()

        res_bad = client.post("/chat/structured", json={"text": "Hello"})
        assert res_bad.status_code == 502
        assert res_bad.json()["error"] == "SCHEMA_VALIDATION_ERROR"
        print("-> [TEST 5 PASSED]: Schema corruption returned structured 502 error.")

        # ----------------------------------------------------
        # 6. Timeout Error Handling (504)
        # ----------------------------------------------------
        print("\n[TEST 6] Testing timeout simulation (504)...")
        class TimeoutClient(client_module.BaseLLMClient):
            async def generate(self, prompt, system_prompt=None):
                raise client_module.LLMTimeoutError("Request timed out after 30s")
            async def generate_stream(self, prompt, system_prompt=None):
                raise client_module.LLMTimeoutError("Stream timed out")
            async def generate_structured(self, prompt, response_model, system_prompt=None):
                raise client_module.LLMTimeoutError("Structured call timed out")

        main_mod.llm_client = TimeoutClient()
        res_to = client.post("/chat", json={"message": "Timeout test"})
        assert res_to.status_code == 504
        assert res_to.json()["error"] == "LLM_TIMEOUT"
        print("-> [TEST 6 PASSED]: 504 timeout verified.")

        # Restore original client
        main_mod.llm_client = orig

    print("\n==================================================")
    print(" ALL ENTERPRISE TEST CASES PASSED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    run_tests()
