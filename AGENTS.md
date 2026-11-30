# AGENTS.md — Continuity, Persona & Architecture Guide

> **Read this file first in every new chat.** It captures the user's learning style, the exact teaching persona, every stage completed so far, the full codebase architecture, environment quirks, and what comes next.

---

## 1. User Persona & How We Learn Together

This project (**Enterprise Production Agentic RAG**) is a **hands-on, stage-by-stage learning & portfolio project** aimed at **Senior AI Engineer** mastery and system design interviews.

### Strict Teaching & Interaction Rules
1. **One stage / one concept at a time — ALWAYS get explicit approval before coding.**
   - Before writing code for any new feature/stage, present a **5-line plan** and wait for `"ok"`, `"lets go"`, or `"start coding"`.
2. **Teach Every Concept as a System Design Principle** (in plain English first, not jargon-heavy):
   - **1. The Problem (Plain English)**: Concrete story/example of what breaks without it.
   - **2. What We Chose & Why**: The exact tool/pattern and why it fits our constraints.
   - **3. Visual (Mermaid Diagram)**: Supported Mermaid types ONLY (`flowchart TD/LR`, `sequenceDiagram`, `erDiagram`, `stateDiagram-v2`, `classDiagram`, `xychart-beta`). *Never use `gantt`.*
   - **4. Small Code Example**: 5–10 lines showing the essence of the idea.
   - **5. The Alternatives Table**: Compare what we chose vs other production options and tradeoffs.
   - **6. The Decision Rule**: One-sentence rule (*"Use X when ___, use Y when ___."*).
   - **7. Senior AI Engineer Interview Card**:
     - How interviewers ask it
     - **STAR-SD** answer framing (Situation → Trade-off → Decision → Result)
     - Follow-up traps interviewers set
   - **8. What Goes Wrong If You Pick Wrong**: Real-world production failure story.
3. **After Every Build**:
   - Explain each created/modified file in plain language + design choices.
   - List **3 Production Failure Modes** for that stage.
   - Update `README.md` with all learned concepts, Mermaid flowcharts, failure modes, and interview Q&As.
4. **Testing & Curl Format**:
   - When the user asks for `curl` to import into **Postman**, provide standard POSIX `curl --location '...'` (single-quoted JSON, `\` continuations) — **NOT** `curl.exe` PowerShell syntax unless they ask for PowerShell.
   - On Windows PowerShell, `curl` is an alias for `Invoke-WebRequest`, so terminal commands use `curl.exe`.

---

## 2. Current Project Status (All 14 Curriculum Stages Complete!)

- **GitHub Repo**: `https://github.com/SiDD01999/Enterprise_Rag.git` (`main` branch)
- **Active Working Folder**: `C:\Users\DEEKSHA_PC\Downloads\sid\AI_Agents_sid\agentic rag`
  *(Note: Earlier stages were built in `c:\Users\DEEKSHA_PC\OneDrive\Documents\AI_Agents_sid\agentic rag` and synced to Downloads. Running `pytest` inside OneDrive can hang due to OneDrive sync file locks — always run `pytest` and `uvicorn` from the **Downloads** folder!)*
- **Verified Test Suite**: **57 passed in 1.44s** (`pytest -v -k "not test_chat.py"`).

### Completed Stages (1 → 14)
- [x] **Stage 1**: FastAPI `/chat`, swappable `BaseLLMClient` (Gemini `gemini-3-flash-preview`, OpenAI-compatible, Mock), timeouts, structured JSON logging.
- [x] **Stage 2**: `PromptTemplate` with variable validation & injection isolation, SSE streaming (`/chat/stream`), Pydantic-validated structured output (`/chat/structured`).
- [x] **Stage 3**: Deterministic `ConfigurableMockLLM` test double, `pytest` suite, GitHub Actions CI (`.github/workflows/ci.yml`).
- [x] **Stage 4**: Multi-tenant API key auth (`secrets.compare_digest` constant-time check) + sliding-window rate limiter (`429` + `Retry-After`).
- [x] **Stage 5**: Async SQLAlchemy (`aiosqlite` dev / `asyncpg` prod, `pool_pre_ping=True`), Alembic migrations (`001_initial`), multi-turn conversations (`/chat`, `GET /conversations`, `GET /conversations/{id}`) with monotonic `created_at` tie-breaking.
- [x] **Stage 5.5**: Domain-First (Vertical Slice) folder refactor (`auth/`, `conversations/`, `generation/`, `ingestion/`, `retrieval/`, `db/`).
- [x] **Stage 6**: Ingestion pipeline (`TextChunker` recursive split `1000`/`200` overlap, `BaseEmbedder` with `GeminiEmbedder` using `gemini-embedding-001` at `outputDimensionality=768` & `MockEmbedder`, `Document` + `DocumentChunk` models, `002_document_chunks`, `POST /ingest`, `GET /ingest/documents`, `GET /ingest/documents/{id}/chunks`).
- [x] **Stage 7**: Hybrid Search (`vector_search.py` cosine similarity + `keyword_search.py` Okapi BM25 + `hybrid.py` RRF $k=60$) + `POST /retrieve` & `POST /rag/chat`.
- [x] **Stage 8**: Multi-Tenancy & RBAC (`admin` → `public/internal/confidential`, `member` → `public/internal`, `viewer` → `public`), `003_rbac_access_level`, SQL pre-filtering (`WHERE tenant_id = ? AND access_level IN ?`), ingestion role guards (`403`), leak tests (`tests/test_rbac_leaks.py`).
- [x] **Stage 9**: Grounded Answers & Guardrails (`guardrails.py` prompt-injection `400` block + PII redaction, `grounding.py` `[N]` citation verification with strip-and-flag vs `strict_grounding=True` fail-closed, empty-context short-circuit at `$0`).
- [x] **Stage 10**: Evaluation Harness (`evals/golden_dataset.json`, `evals/harness.py` computing Recall@K, MRR, Guardrail Pass Rate) + CI regression gate (`tests/test_eval_gate.py`).
- [x] **Stage 11**: Observability (`app/observability/tracer.py` `RequestTrace.span()`, `estimate_cost_usd()`, `UsageTracker`), `X-Request-ID` / `X-Trace-Duration-Ms` middleware, `GET /observability/usage`.
- [x] **Stage 12**: Agentic RAG (`app/agents/tools.py` risk-tiered tools, `react_agent.py` bounded ReAct loop `max_steps` + HITL pause/resume, `POST /agent/run`, `POST /agent/approve/{run_id}`).
- [x] **Stage 13**: Performance & Caching (`app/perf/cache.py` tenant+RBAC-scoped TTL+LRU cache with `invalidate_tenant` on ingest, `app/perf/queue.py` `POST /ingest/async` `202 Accepted` + `GET /ingest/jobs/{job_id}`, `scripts/load_test.py` p50/p95/p99 profiler).
- [x] **Stage 14**: Production Dockerization (`Dockerfile` multi-stage non-root `appuser`, `.dockerignore`, `docker-compose.yml` with `pgvector/pgvector:pg16` + `redis:7-alpine`), `/health` & `/ready` probes.

---

## 3. Codebase Map (Domain-First Vertical Slices)

- `app/main.py`: FastAPI app factory, `lifespan`, `X-Request-ID` tracing middleware, `/health`, `/ready`, `/chat`, `/chat/stream`, `/chat/structured`, `/conversations`, `/conversations/{id}`, mounts all domain routers.
- `app/auth/`: `api_keys.py` (`Tenant`, `ROLE_ACCESS_LEVELS`, `verify_api_key`), `rate_limiter.py` (`SlidingWindowRateLimiter`, `authenticate_and_rate_limit`).
- `app/conversations/`: `service.py` (IDOR-safe CRUD, `get_recent_messages` sliding window, monotonic `add_message`).
- `app/generation/`: `llm_client.py` (`BaseLLMClient`, `GeminiClient`, `OpenAICompatibleClient`, `MockLLMClient`), `prompt_builder.py` (`PromptTemplate`, `QA_WITH_CONTEXT_TEMPLATE`), `guardrails.py`, `grounding.py`.
- `app/ingestion/`: `chunker.py` (`TextChunker`), `embedder.py` (`BaseEmbedder`, `GeminiEmbedder`, `MockEmbedder`), `router.py` (`POST /ingest`, `POST /ingest/async`, `GET /ingest/jobs/{job_id}`, `GET /ingest/documents`, `GET /ingest/documents/{id}/chunks`).
- `app/retrieval/`: `vector_search.py`, `keyword_search.py` (BM25), `hybrid.py` (RRF), `router.py` (`POST /retrieve`, `POST /rag/chat`).
- `app/observability/`: `tracer.py` (`RequestTrace`, `estimate_cost_usd`, `usage_tracker`), `router.py` (`GET /observability/usage`).
- `app/agents/`: `tools.py` (`search_docs`, `get_usage_stats`, `create_support_ticket`), `react_agent.py` (`run_react_loop`, `resume_after_approval`, `agent_store`), `router.py` (`POST /agent/run`, `POST /agent/approve/{run_id}`).
- `app/perf/`: `cache.py` (`ResponseCache`, `build_cache_key`), `queue.py` (`IngestionJobManager`).
- `app/db/`: `session.py` (`DATABASE_URL`, `get_db`), `models.py` (`Conversation`, `Message`, `Document`, `DocumentChunk`).
- `migrations/versions/`: `001_initial_schema.py`, `002_document_chunks.py`, `003_rbac_access_level.py`.
- `evals/`: `golden_dataset.json`, `harness.py`.
- `scripts/`: `load_test.py`.
- `tests/`: `conftest.py` + 10 test modules (57 passing tests excluding live `test_chat.py`).

---

## 4. Provisioned Dev/Test API Keys & Commands

### Provisioned `X-API-Key` Values (`app/auth/api_keys.py`)
| Key | `client_id` | `role` | `rate_limit_per_minute` |
|-----|-------------|--------|-------------------------|
| `dev-key-123` | `dev_client` | `admin` | `5` |
| `enterprise-key-999` | `enterprise_corp` | `admin` | `60` |
| `enterprise-member-key` | `enterprise_corp` | `member` | `60` |
| `enterprise-viewer-key` | `enterprise_corp` | `viewer` | `60` |
| `test-api-key-ci` | `ci_test_runner` | `admin` | `1000` |

### Local Commands (Run from Downloads Folder)
```powershell
# 1. Apply DB migrations
alembic upgrade head

# 2. Run all 57 deterministic tests ($0 API cost)
python -m pytest -v -k "not test_chat.py"

# 3. Start local server
uvicorn app.main:app --reload --port 8000

# 4. Run full Postgres + pgvector + Redis stack
docker compose up --build
```

### Security Note
- `GEMINI_API_KEY` lives ONLY in local `.env` (gitignored). Never hardcode API keys in Python files.

---

## 5. What We Can Do Next (Post-Stage 14 Roadmap)

When the user starts a new chat, greet them knowing all 14 stages are complete and offer these next-level upgrades (always giving a 5-line plan before coding):
1. **Native `pgvector` Migration (`VECTOR(768)` + HNSW Index)** — Upgrade `document_chunks.embedding` from `JSON` to real `pgvector` cosine distance (`<=>`) in PostgreSQL + `tsvector` GIN index for BM25 at 1M+ chunks.
2. **Redis-Backed Distributed Rate Limiter & Cache** — Swap in-memory `SlidingWindowRateLimiter` and `ResponseCache` to `redis.asyncio` so multiple Uvicorn/Kubernetes workers share state.
3. **PDF / Markdown File Upload (`UploadFile` + PyMuPDF)** — Add `POST /ingest/file` with page-number metadata extraction.
4. **Live Cloud Deployment** — Deploy to Google Cloud Run / AWS ECS / Render + verify live `docker compose` stack.
5. **Mock Senior AI Engineer System Design Interviews** — Practice whiteboard & follow-up trap questions using this exact codebase.
