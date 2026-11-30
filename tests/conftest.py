import os
from typing import AsyncGenerator, AsyncIterator, Dict, List, Optional, Tuple, Type, TypeVar
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

os.environ["LLM_PROVIDER"] = "mock"
os.environ["LLM_MODEL"] = "test-mock-model"
os.environ["LLM_TIMEOUT_SECONDS"] = "5.0"

from app.db.models import Base
from app.db.session import get_db
from app.main import app
import app.main as main_module
from app.generation.llm_client import BaseLLMClient, LLMResult
from app.auth.rate_limiter import rate_limiter
from app.agents.react_agent import agent_store
from app.observability.tracer import usage_tracker
from app.perf.cache import response_cache
from app.perf.queue import job_manager
from app.ingestion.embedder import MockEmbedder
from app.ingestion.router import get_embedder_dep

T = TypeVar("T", bound=BaseModel)

# Isolated in-memory SQLite engine for fast, zero-dependency testing
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"
test_engine = create_async_engine(TEST_DATABASE_URL, echo=False)
TestAsyncSessionLocal = async_sessionmaker(
    bind=test_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
    async with TestAsyncSessionLocal() as session:
        yield session


class ConfigurableMockLLM(BaseLLMClient):
    """Enterprise test double allowing deterministic behavior and failure injection."""

    def __init__(
        self,
        default_response: str = "Mocked LLM test answer",
        stream_chunks: Optional[List[str]] = None,
        raise_on_generate: Optional[Exception] = None,
        raise_on_stream: Optional[Exception] = None,
        raise_on_structured: Optional[Exception] = None,
        structured_responses: Optional[List[Dict]] = None,
    ):
        self.default_response = default_response
        self.stream_chunks = stream_chunks or ["Chunk1 ", "Chunk2 ", "Chunk3"]
        self.raise_on_generate = raise_on_generate
        self.raise_on_stream = raise_on_stream
        self.raise_on_structured = raise_on_structured
        self.structured_responses: List[Dict] = list(structured_responses or [])
        self.call_count = 0
        self.last_prompt = ""
        self.last_system_prompt = None
        self.last_history: Optional[List[Dict[str, str]]] = None

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        self.last_history = history
        if self.raise_on_generate:
            raise self.raise_on_generate
        return LLMResult(
            text=self.default_response,
            prompt_tokens=10,
            completion_tokens=15,
            total_tokens=25,
            model="mock-deterministic",
        )

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncIterator[str]:
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        self.last_history = history
        if self.raise_on_stream:
            raise self.raise_on_stream
        for chunk in self.stream_chunks:
            yield chunk

    async def generate_structured(
        self, prompt: str, response_model: Type[T], system_prompt: Optional[str] = None
    ) -> Tuple[T, LLMResult]:
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt
        if self.raise_on_structured:
            raise self.raise_on_structured

        if self.structured_responses:
            sample_payload = self.structured_responses.pop(0)
        else:
            sample_payload = {
                "sentiment": "positive",
                "confidence_score": 0.98,
                "summary": "Mocked test summary",
                "key_points": ["Key reason 1", "Key reason 2"],
            }
        validated = response_model.model_validate(sample_payload)
        result = LLMResult(
            text=validated.model_dump_json(),
            prompt_tokens=20,
            completion_tokens=25,
            total_tokens=45,
            model="mock-deterministic",
        )
        return validated, result


@pytest.fixture(autouse=True)
async def setup_test_db():
    """Creates clean DB tables before each test and drops them after."""
    app.dependency_overrides[get_db] = override_get_db
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
async def auto_reset_rate_limiter():
    """Ensures clean rate limiter, usage tracker, agent store, cache, and job queue state."""
    await rate_limiter.reset()
    await usage_tracker.reset()
    await agent_store.reset()
    await response_cache.reset()
    await job_manager.reset()
    yield
    await rate_limiter.reset()
    await usage_tracker.reset()
    await agent_store.reset()
    await response_cache.reset()
    await job_manager.reset()


@pytest.fixture
def mock_llm() -> ConfigurableMockLLM:
    """Fixture providing a configurable mock LLM injected into the application."""
    test_double = ConfigurableMockLLM()
    main_module.llm_client = test_double
    yield test_double
    main_module.llm_client = None


@pytest.fixture
def mock_embedder() -> MockEmbedder:
    """Fixture providing a deterministic MockEmbedder injected into ingestion routes."""
    embedder = MockEmbedder()
    app.dependency_overrides[get_embedder_dep] = lambda: embedder
    return embedder


@pytest.fixture
def client(mock_llm: ConfigurableMockLLM, mock_embedder: MockEmbedder):
    """FastAPI TestClient fixture with mock LLM, mock embedder, and default authenticated CI test key."""
    main_module.llm_client = mock_llm
    with TestClient(app, headers={"X-API-Key": "test-api-key-ci"}) as test_client:
        main_module.llm_client = mock_llm
        yield test_client
    main_module.llm_client = None
