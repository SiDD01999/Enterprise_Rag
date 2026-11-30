# Enterprise Production AI Engineering: Master Guide

A hands-on, stage-by-stage implementation of production-grade AI engineering. This repository moves beyond beginner tutorials to build resilient, scalable, and observable LLM microservices ready for enterprise deployment.

---

## 🗺️ Master Curriculum & Progress

- [x] **Stage 1**: Minimal LLM API, Provider Abstraction, Config, Timeouts, Retries, Observability
- [x] **Stage 2**: Prompt Templates, SSE Streaming, Validated Structured Output
- [x] **Stage 3**: Deterministic Mocked LLM Testing, Test Doubles, GitHub Actions CI Pipeline
- [x] **Stage 4**: Multi-Tenant Auth, Constant-Time API Keys, Sliding-Window Rate Limiting
- [x] **Stage 5**: PostgreSQL, Async SQLAlchemy, Alembic Migrations, Stored Conversations
- [x] **Stage 5.5**: Domain-First Folder Refactor — Layer-First → Vertical Slices
- [x] **Stage 6**: Ingestion Pipeline: Chunking Strategies, Embeddings, Document Storage
- [x] **Stage 7**: Hybrid Search: Keyword (BM25) + Vector Search with Reciprocal Rank Fusion (RRF)
- [x] **Stage 8**: Multi-Tenancy & RBAC: Permission Filters inside SQL/Vector Queries, Leak Testing
- [x] **Stage 9**: Grounded Answers: Citations, Hallucination Checks, Guardrails
- [x] **Stage 10**: Evaluation Harness: Golden Sets, Automated Regression Gates in CI
- [x] **Stage 11**: End-to-End Observability: OpenTelemetry Tracing, Per-Stage Latency, Token/Cost Tracking
- [x] **Stage 12**: Agentic Tool Execution: Step Budgets, ReAct Loops, Human-in-the-Loop Approval Gates
- [x] **Stage 13**: Caching, Async Queues, Load Testing, Bottleneck Profiling
- [x] **Stage 14**: Production Dockerization, Cloud Deployment, Interview Playbooks *(All 14 Stages Complete!)*

---

## 🧠 Core Enterprise Principles & Concepts Learned

### 1. Swappable Provider Abstraction (`BaseLLMClient`)
* **Why it matters**: Enterprise applications must never tightly couple business logic to a single model vendor.
* **The Solution**: An abstract interface (`BaseLLMClient`) with standardized output (`LLMResult`) normalizing diverse vendor responses (Google Gemini, OpenAI, Groq, Mock) into consistent fields (`text`, `prompt_tokens`, `completion_tokens`, `total_tokens`).

### 2. Prompt Templates & Injection Isolation (`PromptTemplate`)
* **The Naive Way**: Formatted f-strings (`f"Translate {user_input}"`) directly inside route functions.
* **The Production Disaster**: Missing variables crash production at runtime (`KeyError`). Malicious inputs inject override instructions directly into system logic.
* **The Solution**: Pre-compiled `PromptTemplate` objects validate required parameters *before* spending tokens and separate immutable **System Instructions** from untrusted **User Data**.

### 3. Real-Time Streaming & TTFT Optimization (`/chat/stream`)
* **The Naive Way**: Waiting 5–8 seconds for the entire response before returning HTTP 200.
* **The Production Disaster**: Users think the app is frozen; corporate proxies and load balancers drop idle TCP sockets (`504 Gateway Timeout`).
* **The Solution**: Server-Sent Events (**SSE**) emit token deltas immediately. Perceived latency drops from **~5000ms (TTOT)** down to **~300ms (TTFT)**, while `X-Accel-Buffering: no` prevents proxy buffering.

### 4. Validated Structured Output (`/chat/structured`)
* **The Naive Way**: Asking the LLM to *"please output JSON"* and calling `json.loads()`.
* **The Production Disaster**: LLMs wrap JSON in markdown, omit keys, or return invalid types, crashing downstream databases.
* **The Solution**: Model-level JSON mode (`responseMimeType: "application/json"`) paired with **Pydantic runtime validation** (`model.model_validate_json()`).

### 5. Mocked LLM Testing & CI Pipeline (`pytest` + GitHub Actions)
* **The Naive Way**: Calling live external APIs during automated testing.
* **The Production Disaster**: Tests burn real money on every PR; network slowdowns cause flaky CI; private API keys risk leakage.
* **The Solution**: `ConfigurableMockLLM` test double simulates successes, streams, timeouts (504), and outages (502). All 17 tests run in **0.41 seconds** for **$0.00**.

### 6. Multi-Tenant Auth & Sliding-Window Rate Limiting (`auth.py` & `rate_limiter.py`)
* **The Naive Way**: Checking keys with `==` and having no throttling.
* **The Production Disaster**: Timing attacks leak key bytes; **Noisy Neighbors** exhaust shared LLM budgets; fixed windows allow 2x boundary bursts.
* **The Solution**: Constant-time verification (`secrets.compare_digest`), tenant tier resolution, and a thread-safe **Sliding-Window Log** limiter returning HTTP 429 + `Retry-After`.

### 7. PostgreSQL Persistence, Alembic Migrations & Multi-Turn Memory (`app/db/`, `migrations/`)
* **The Naive Way**: Storing chat history in a Python dictionary `history = {}` in RAM, or running `CREATE TABLE` scripts manually in production.
* **The Production Disaster**:
  1. *Data Loss on Restart*: Every server deploy or crash wipes out all user conversations.
  2. *Context Window Overflow*: Loading 500 historical messages into the prompt exceeds model token limits and balloons API costs.
  3. *IDOR (Cross-Tenant Leaks)*: Fetching `SELECT * FROM conversations WHERE id = ?` without checking `tenant_id` lets Tenant B read Tenant A's private chats.
  4. *Schema Drift*: Manual DB edits cause production crashes when code expects columns that don't exist yet.
* **The Solution**:
  - **Async SQLAlchemy 2.0 (`asyncpg` / `aiosqlite`)**: Non-blocking database I/O with production connection pooling (`pool_pre_ping=True`).
  - **Alembic Migrations**: Version-controlled, reversible schema evolution (`alembic upgrade head`).
  - **Sliding Context Window**: Fetches only the most recent $N=10$ messages ordered chronologically.
  - **Query-Level Tenant Isolation**: Every query enforces `WHERE id = ? AND tenant_id = ?`.

### 8. Domain-First Folder Architecture (Vertical Slice Design)
* **The Naive Way**: Grouping code by technical role — `services/`, `routes/`, `utils/` — regardless of what business problem each file solves.
* **The Production Disaster**: As the codebase grows, `services/` becomes a junk drawer. A new engineer can't tell whether `auth.py` and `llm_client.py` are related. A bug in retrieval means hunting through 15+ unrelated files.
* **The Two Schools**:
  - **Layer-First** (what most tutorials teach): Group by *what code does technically* — `services/`, `routes/`, `db/`. Fast to start, breaks down after ~15 files.
  - **Domain-First / Vertical Slices** (what production teams use): Group by *what business problem the code solves* — `auth/`, `generation/`, `ingestion/`, `retrieval/`. Each domain owns its own router, service, and schemas.
* **The Solution**: Refactored to domain-first. Each folder is a self-contained unit:
  - `app/auth/` — API key verification + rate limiting
  - `app/conversations/` — multi-turn chat persistence
  - `app/generation/` — LLM clients + prompt building
  - `app/ingestion/` — document loading (Stage 6)
  - `app/retrieval/` — vector search + reranking (Stage 7)
  - `app/db/` — shared ORM models + session (infrastructure, not a domain)

---

### 9. Stage 6: Ingestion Pipeline (`app/ingestion/`)
* **Recursive Character Splitting (`TextChunker`)**: Splits on `\n\n` → `\n` → `. ` → ` ` → `""` with configurable `chunk_size=1000` and `chunk_overlap=200` so sentences and paragraphs stay intact.
* **Swappable Embedder (`BaseEmbedder`)**: `GeminiEmbedder` (`text-embedding-004`, 768 dims) and `MockEmbedder` (deterministic SHA-256 vectors for \$0 CI tests). Uses `embed_batch()` for 1 HTTP round-trip per document instead of N.
* **Provenance & Tenant Isolation (`Document`, `DocumentChunk`)**: Stores `embedding_model` version on every chunk and denormalizes `tenant_id` onto `document_chunks` for IDOR-safe direct chunk queries.

```mermaid
flowchart LR
    DOC["Raw Text (POST /ingest)"] --> CHUNK["TextChunker\nRecursive Split + Overlap"]
    CHUNK --> EMB["BaseEmbedder.embed_batch()\n1 HTTP call for N chunks"]
    EMB --> DB[("PostgreSQL / SQLite\ndocuments + document_chunks")]
```

**3 Production Failure Modes (Ingestion):**
1. **Embedding Model Mismatch**: Querying v1 vectors with a v2 embedding model produces nonsensical search results because the vector spaces are incompatible. Always version-stamp chunks with `embedding_model`.
2. **N+1 Embedding API Calls**: Calling `embed()` in a loop for 50 chunks causes 50x latency and hits rate limits. Always use `embed_batch()`.
3. **Naive Fixed-Size Chunking**: Splitting blindly every N characters cuts tables and sentences in half, permanently capping RAG answer quality.

---

### 10. Stage 7: Hybrid Search & Grounded RAG (`app/retrieval/`)
* **Vector Search (`vector_search.py`)**: Cosine similarity over tenant-scoped chunks (catches synonyms and paraphrasing). Enforces `WHERE tenant_id = ?` *before* ranking.
* **BM25 Keyword Search (`keyword_search.py`)**: Okapi BM25 lexical scoring ($k_1=1.5, b=0.75$) so exact identifiers like `ERR_AUTH_4019` or SKUs are never blurred by embeddings.
* **Reciprocal Rank Fusion (`hybrid.py`)**: Merges vector and BM25 rankings using rank positions only ($\frac{1}{k + \text{rank}}$ with $k=60$), avoiding brittle score normalization.
* **Grounded RAG (`POST /retrieve`, `POST /rag/chat`)**: Injects top-K fused chunks into `QA_WITH_CONTEXT_TEMPLATE` and returns cited `sources`.

```mermaid
flowchart LR
    Q["User Question"] --> V["Vector Search\n(Semantic)"]
    Q --> K["BM25 Search\n(Exact Terms)"]
    V --> RRF["RRF Fusion (k=60)"]
    K --> RRF
    RRF --> TOP["Top-K Chunks"]
    TOP --> LLM["QA_WITH_CONTEXT_TEMPLATE\nGrounded Answer + Sources"]
```

**3 Production Failure Modes (Retrieval):**
1. **Pure Vector Blindness on Exact Codes**: Embeddings blur error codes (`ERR_AUTH_4019`) and SKUs — always pair with BM25.
2. **Post-Filtering Tenant Leaks**: Applying `LIMIT K` before `tenant_id` filtering lets another tenant's chunks crowd out results or leak data.
3. **Brittle Score Normalization**: Adding raw cosine (`0–1`) + raw BM25 (`0–25`) without RRF lets BM25 dominate or break when query lengths change.

### 11. Production Bug Case Study: Non-Unique Timestamp Tie-Breaking (`conversations/service.py`)
* **The Bug**: Under fast responses (<1ms, e.g., cached or mocked LLMs), `user` and `assistant` messages can receive the exact same `created_at` timestamp. `ORDER BY created_at DESC` then has no deterministic tie-breaker, which can flip message order (`assistant` before `user`) in both the UI and multi-turn LLM history.
* **The Fix**: Enforce **monotonic `created_at` per conversation** in `add_message()` (`max(now, last_created_at + 1µs)`), or use a dedicated `sequence_number` column in high-throughput distributed systems.

---

### 12. Stage 8: Multi-Tenancy & RBAC (`auth/api_keys.py`, `retrieval/`, `ingestion/`)
* **Role Hierarchy**: `admin` (`public`, `internal`, `confidential`), `member` (`public`, `internal`), `viewer` (`public`).
* **Pre-Retrieval SQL Filtering**: Both `vector_search` and `keyword_search` enforce `WHERE tenant_id = ? AND access_level IN ?` **before** ranking and `LIMIT K`.
* **Ingestion Guard**: Callers cannot ingest documents above their role's clearance (`403 Forbidden`).

```mermaid
flowchart TD
    REQ["User Query + X-API-Key"] --> AUTH["Resolve Tenant + Role\ne.g. viewer -> ['public']"]
    AUTH --> SQL["SQL Pre-Filter\nWHERE tenant_id = ? AND access_level IN ('public')"]
    SQL --> SEARCH["Vector + BM25 + RRF"]
    SEARCH --> LLM["Prompt never sees unauthorized chunks"]
```

**3 Production Failure Modes (RBAC):**
1. **Post-Filtering Starvation**: Fetching `top_k` globally and filtering in Python leaves 0 chunks when all top hits are confidential.
2. **Prompt-Only Security**: Telling the LLM *"don't reveal confidential docs"* is bypassed by prompt injection — security must live in SQL/retrieval.
3. **Cross-Endpoint Gaps**: Locking `/rag/chat` while forgetting `/ingest/documents/{id}/chunks` leaves an IDOR backdoor.

---

### 13. Stage 9: Grounded Answers, Citations & Guardrails (`generation/guardrails.py`, `grounding.py`)
* **Input Guardrails (`check_input_guardrails`)**: Blocks prompt-injection/jailbreak attempts before spending embedding or LLM tokens (`400 GUARDRAIL_BLOCKED`).
* **Empty-Context Short-Circuit**: When 0 chunks are retrieved, `/rag/chat` returns `"Information not available in context."` immediately at \$0 LLM cost.
* **Citation Verification (`verify_and_clean_citations`)**: Numbers context `[1]..[K]`, extracts `[N]` from the LLM output, and either **strips & flags** invalid citations (default) or **fails closed** (`strict_grounding=True`).
* **Output PII Redaction (`redact_pii`)**: Masks emails, SSNs, and phone numbers before returning the response.

```mermaid
flowchart LR
    Q["Question"] --> IG["Input Guardrail"]
    IG -->|Clean| RET["Hybrid Search + RBAC"]
    RET -->|0 chunks| SC["Short-Circuit\n$0 LLM tokens"]
    RET -->|1..K chunks| LLM["LLM with [1]..[K]"]
    LLM --> CIT["Citation Verifier"]
    CIT --> PII["PII Redactor"]
    PII --> OUT["Verified Response"]
```

**3 Production Failure Modes (Grounding & Guardrails):**
1. **Hallucinated Citations**: LLM invents `[9]` when only 3 chunks exist — UI renders broken links or false authority.
2. **Unconstrained Empty-Context Generation**: Calling the LLM when retrieval returns 0 chunks invites pre-training hallucination (e.g., Air Canada chatbot liability).
3. **PII Leakage in RAG**: Sensitive emails/SSNs inside ingested internal docs get echoed verbatim to end users without post-generation redaction.

---

### 14. Stage 10: Evaluation Harness & CI Regression Gates (`evals/golden_dataset.json`, `evals/harness.py`)
* **Decoupled Metrics**: Measures **Retrieval** (`Recall@K`, `MRR`) separately from **Safety & Grounding** (`Guardrail Pass Rate` for injection, RBAC leaks, and empty-context short-circuiting).
* **Golden Dataset (`evals/golden_dataset.json`)**: Version-controlled corpus + queries + safety traps.
* **CI Gate (`tests/test_eval_gate.py`)**: Fails GitHub Actions CI automatically if `Recall@3 < 0.85`, `MRR < 0.70`, or `Guardrail Pass Rate < 1.0`.

```mermaid
flowchart LR
    GS["Golden Dataset"] --> HAR["Eval Harness"]
    HAR --> M["Recall@3 + MRR + Safety"]
    M --> GATE{"Pass Thresholds?"}
    GATE -->|Yes| OK["CI Green"]
    GATE -->|No| FAIL["Block Merge"]
```

**3 Production Failure Modes (Evaluations):**
1. **Testing Only End-to-End Answers**: Hides whether a failure came from bad chunking/retrieval vs a bad prompt.
2. **Vibe-Based Manual Testing**: Engineers test 3 favorite prompts, ship, and silently break 40% of exact-code queries.
3. **Live-API Evals in Every PR**: Calling real paid LLMs on every commit makes CI slow, flaky, and expensive — use deterministic evals on PRs and LLM-as-a-Judge nightly.

---

### 15. Stage 11: End-to-End Observability (`app/observability/`)
* **Correlation Middleware (`X-Request-ID`)**: Propagates or generates `trace_id` on every HTTP request and returns `X-Request-ID` + `X-Trace-Duration-Ms` headers.
* **Per-Stage Spans (`RequestTrace.span()`)**: Records `guardrail.input`, `retrieval.embed`, `retrieval.vector`, `retrieval.bm25`, `generation.llm`, and `guardrail.output` durations in ms.
* **Cost Attribution (`estimate_cost_usd`, `GET /observability/usage`)**: Tracks token and USD spend per tenant.

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant MW as Middleware
    participant RAG as /rag/chat Spans
    Client->>MW: POST /rag/chat (X-Request-ID)
    MW->>RAG: guardrail.input -> embed -> vector -> bm25 -> llm -> guardrail.output
    RAG-->>MW: spans_ms + estimated_cost_usd
    MW-->>Client: 200 OK + X-Request-ID + X-Trace-Duration-Ms
```

**3 Production Failure Modes (Observability):**
1. **Single Total-Latency Number**: Logging only `latency_ms` hides whether embedding, DB, or the LLM caused a 4.8s spike.
2. **Missing Correlation IDs**: Without `X-Request-ID`, you cannot tie an HTTP 500 or user complaint to the exact span and log lines.
3. **No Per-Tenant Cost Tracking**: One script hitting `/chat` with huge prompts can burn thousands of dollars before Finance knows which tenant caused it.

---

### 16. Stage 12: Agentic Tool Execution (`app/agents/`)
* **Risk-Tiered Tool Registry (`tools.py`)**: Read-only tools (`search_docs`, `get_usage_stats`) auto-execute with tenant RBAC; write tools (`create_support_ticket`) carry `requires_approval=True`.
* **Bounded ReAct Loop (`react_agent.py`)**: Structured JSON actions (`AgentDecision`) with a hard `max_steps` budget (`budget_exhausted` cutoff) to prevent infinite loops.
* **HITL Approval Gates (`POST /agent/run`, `POST /agent/approve/{run_id}`)**: High-risk tools pause execution (`pending_approval`) and persist tenant-isolated run state until human approval.

```mermaid
flowchart LR
    GOAL["Goal"] --> STEP{"step < max_steps?"}
    STEP -->|No| STOP["budget_exhausted"]
    STEP -->|Yes| DEC["AgentDecision JSON"]
    DEC -->|final_answer| DONE["completed"]
    DEC -->|tool_call| RISK{"requires_approval?"}
    RISK -->|No| EXEC["Run Tool + Observe"] --> STEP
    RISK -->|Yes| PAUSE["pending_approval"] --> HUM{"Approve?"}
    HUM -->|Yes| EXEC
    HUM -->|No| REJ["rejected"]
```

**3 Production Failure Modes (Agentic Execution):**
1. **Unbounded Loops**: Without `max_steps`, a failing tool causes 100+ retries and runaway LLM bills.
2. **Unattended Write Side Effects**: Letting an agent create tickets, delete rows, or send emails without HITL gates turns prompt mistakes into real outages.
3. **Cross-Tenant Approval IDOR**: Failing to bind `run_id` to `tenant_id` lets Tenant B approve or inspect Tenant A's paused agent runs.

---

### 17. Stage 13: Caching, Async Queues & Load Profiling (`app/perf/`, `scripts/load_test.py`)
* **Tenant + RBAC-Scoped TTL/LRU Cache (`perf/cache.py`)**: Keys cached `/rag/chat` answers on `(tenant_id, sorted(allowed_access_levels), normalized_question, top_k, strict_grounding)`. Cache hits return in `<1ms` at `\$0.00` cost.
* **Per-Tenant Cache Invalidation**: Whenever a tenant ingests a new document (`/ingest` or `/ingest/async`), `invalidate_tenant(tenant_id)` evicts all cached answers for that tenant so stale answers are never served.
* **Async Background Ingestion Queue (`POST /ingest/async` -> `202 Accepted`)**: Returns `job_id` immediately in `<5ms`, runs chunking + batch embedding + DB persistence in the background, and exposes IDOR-safe polling at `GET /ingest/jobs/{job_id}`.
* **Percentile Bottleneck Profiling (`scripts/load_test.py`)**: Measures **RPS, p50, p95, p99** rather than misleading averages (e.g., 95 fast requests at 100ms + 5 slow requests at 10s have mean 595ms, but p99 exposes the 10s tail).

```mermaid
flowchart TD
    Q["POST /rag/chat"] --> KEY["Build Cache Key:\n(tenant_id, role_levels, query, top_k)"]
    KEY --> HIT{"Cache Hit?"}
    HIT -->|Yes| FAST["Return in <1ms\n$0.00 LLM cost, cache_hit=true"]
    HIT -->|No| RAG["Hybrid Search + LLM"]
    RAG --> STORE["Save in TTL Cache"] --> OUT["Return Answer"]

    UP["POST /ingest/async"] --> JOB["Create job_id\nReturn 202 Accepted"]
    JOB --> BG["Background Worker\nChunk -> Batch Embed -> DB"]
    BG --> INV["Invalidate Tenant Cache\nMark Job completed"]
```

**3 Production Failure Modes (Performance & Caching):**
1. **Cross-Tenant / RBAC Cache Poisoning**: Keying cache on `question` alone lets a `viewer` receive an `admin`'s cached confidential answer.
2. **Stale Cache After Document Updates**: Without `invalidate_tenant()` on new ingests, users keep receiving outdated answers for hours.
3. **Synchronous Upload Timeouts**: Blocking HTTP workers on 200-page PDFs causes `504 Gateway Timeout` — always offload heavy ingestion to `202 Accepted` background jobs.

**Expected Senior AI Engineer Interview Q&As (Stage 13):**
* **Q: What security bug can caching introduce in multi-tenant RBAC RAG?**
  > *A: Keying the cache only by query text leaks `confidential` answers cached by an `admin` to a `viewer` asking the same question. Always include `tenant_id` and `allowed_access_levels` in the cache key.*
* **Q: Why return `202 Accepted` for large document ingestion instead of `200 OK`?**
  > *A: Chunking + embedding + indexing large files can exceed load-balancer timeouts (30-60s). `202 Accepted` decouples upload receipt from background processing and lets clients poll `GET /ingest/jobs/{job_id}`.*
* **Q: Why optimize for p95/p99 instead of average latency?**
  > *A: Averages hide tail spikes caused by DB pool exhaustion, lock contention, or upstream retries. p95/p99 tells you what your worst 1-5% of users actually experience.*

---

### 18. Stage 14: Production Dockerization, Cloud Deployment & Master Interview Playbook
* **Multi-Stage Non-Root `Dockerfile`**: Compiles dependencies in a builder stage and copies only runtime packages into a slim `python:3.12-slim` image running as non-root `appuser`.
* **`.dockerignore` Secret Hygiene**: Prevents `.env`, `*.db`, `.git`, and caches from ever being baked into container images.
* **Liveness (`/health`) vs Readiness (`/ready`) Probes**: `/health` confirms the process is alive; `/ready` verifies `SELECT 1` on PostgreSQL and initialized `llm_client` (`503` if unready).
* **Full Cloud Stack (`docker-compose.yml`)**: `api` + `pgvector/pgvector:pg16` + `redis:7-alpine` with healthcheck-ordered startup:
  ```bash
  docker compose up --build
  ```

```mermaid
flowchart LR
    USER["Users / Clients"] --> LB["Load Balancer\nPolls GET /ready"]
    LB --> API["FastAPI Containers\n(non-root appuser)"]
    API --> REDIS[("Redis 7\nRate Limit + Cache")]
    API --> PG[("PostgreSQL 16 + pgvector\nConversations, Chunks, Vectors")]
    API --> LLM["Gemini / OpenAI API"]
```

**3 Production Failure Modes (Deployment):**
1. **No `.dockerignore`**: Baking `.env` or local SQLite DBs into an image leaks production secrets into container registries.
2. **Running as `root` in Docker**: Any RCE vulnerability in a dependency grants root access inside the container.
3. **Missing `/ready` Probe**: Load balancers route live user requests to a booting pod before `alembic upgrade head` or `llm_client` initialization finishes.

---

### 🎓 Master Senior AI Engineer Interview Playbook (Stages 1–14)

| Topic | The 1-Sentence Senior Answer |
|-------|------------------------------|
| **LLM Abstraction** | Hide vendors behind `BaseLLMClient` + `BaseEmbedder` so model retirements or outages are a 1-file config swap. |
| **Chunking** | Recursive character splitting (`1000` chars, `200` overlap) preserves sentence/paragraph boundaries without cutting mid-thought. |
| **Hybrid Search** | Combine Vector (semantic) + BM25 (exact error codes/SKUs) using **RRF ($k=60$)** to avoid brittle score normalization. |
| **Multi-Tenancy & RBAC** | Filter `WHERE tenant_id = ? AND access_level IN ?` **inside SQL before ranking**, never post-filter in Python. |
| **Grounding & Guardrails** | Block injection pre-LLM, short-circuit on 0 chunks (`$0`), verify `[N]` citations post-LLM, and redact PII. |
| **Evals & CI** | Decouple Retrieval (`Recall@K`, `MRR`) from Safety (`Guardrail Pass Rate`) in a CI regression gate (`$0` mocked PRs). |
| **Observability** | Propagate `X-Request-ID`, wrap every pipeline stage in `trace.span()`, and track per-tenant token + USD spend. |
| **Agentic RAG** | Bound ReAct loops with `max_steps`, validate decisions with Pydantic, and pause write tools behind HITL `/agent/approve/{id}`. |
| **Perf & Caching** | Key cache on `(tenant_id, allowed_access_levels, query, top_k)`, invalidate per tenant on ingest, and offload heavy uploads to `202 Accepted`. |

---

## 📊 System Design Architecture & Flowcharts

### 0. Domain-First Folder Structure (Stage 5.5)

```
agentic-rag/
│
├── app/
│   ├── main.py                    ← FastAPI app factory, mounts all routers
│   ├── schemas.py                 ← Shared Pydantic models (request/response)
│   ├── logger.py                  ← Shared structured logger
│   │
│   ├── auth/                      ← 🔐 DOMAIN: Identity & Rate Limiting
│   │   ├── api_keys.py            ← Tenant model, constant-time key verification
│   │   └── rate_limiter.py        ← Sliding-window rate limiter, 429 enforcement
│   │
│   ├── conversations/             ← 💬 DOMAIN: Multi-turn Chat Memory
│   │   └── service.py             ← create/get/list conversations, sliding context
│   │
│   ├── generation/                ← 🤖 DOMAIN: LLM Calls & Prompt Engineering
│   │   ├── llm_client.py          ← GeminiClient, OpenAIClient, MockClient, factory
│   │   └── prompt_builder.py      ← PromptTemplate, SENTIMENT_EXTRACTION_TEMPLATE
│   │
│   ├── ingestion/                 ← 📥 DOMAIN: Document Loading (Stage 6 →)
│   │
│   ├── retrieval/                 ← 🔍 DOMAIN: Vector Search + Reranking (Stage 7 →)
│   │
│   └── db/                        ← 🗄️ SHARED: DB session + ORM models (infrastructure)
│       ├── session.py             ← Async engine, pool_pre_ping, get_db dependency
│       └── models.py              ← Conversation + Message ORM models
│
├── migrations/                    ← Alembic version-controlled schema history
├── tests/
│   ├── conftest.py                ← ConfigurableMockLLM, in-memory SQLite fixtures
│   ├── test_auth_and_ratelimit.py
│   ├── test_conversations.py
│   └── test_mocked_endpoints.py
│
├── .env / alembic.ini / requirements.txt
└── README.md
```

**Design Rule**: `app/db/` stays shared because ORM models are *infrastructure*, not a business domain. Everything else is a vertical slice.

---

### Domain-First vs Layer-First Decision Flowchart

```mermaid
flowchart TD
    A[Starting a new project?] --> B{How many distinct pipelines?}
    B -->|1 thing e.g. simple CRUD API| C["Layer-First ✅\nservices/ routes/ db/\nFast to start"]
    B -->|3+ distinct pipelines| D{Team size?}
    D -->|Solo or 2 engineers| E["Layer-First is OK short-term\nbut plan to refactor"]
    D -->|3+ engineers or growing| F["Domain-First ✅\nauth/ generation/\ningestion/ retrieval/\nEach team owns a folder"]
    F --> G["Each domain:\n• owns its router\n• owns its service logic\n• has its own tests\n• can become a microservice"]
```

---

### 1. Relational Database Schema (ER Diagram)

```mermaid
erDiagram
    CONVERSATIONS {
        string id PK "UUID (36)"
        string tenant_id "Indexed Tenant ID"
        string title "Conversation Title"
        datetime created_at "UTC Timestamp"
        datetime updated_at "UTC Timestamp"
    }

    MESSAGES {
        string id PK "UUID (36)"
        string conversation_id FK "Indexed FK -> conversations.id (CASCADE)"
        string role "user | assistant | system"
        text content "Message Payload"
        string model "LLM Model Used"
        int prompt_tokens "Input Token Count"
        int completion_tokens "Output Token Count"
        int total_tokens "Total Token Count"
        datetime created_at "UTC Timestamp"
    }

    CONVERSATIONS ||--o{ MESSAGES : "has many"
```

---

### 2. Multi-Turn Stored Conversation Flow (`POST /chat`)

```mermaid
flowchart TD
    Client["Client POST /chat (X-API-Key, message, optional conversation_id)"] --> Auth["Auth & Sliding-Window Rate Limit"]
    Auth -- Invalid / Throttled --> Err401_429["Return 401 or 429"]
    Auth -- Allowed --> CheckConv{"conversation_id provided?"}

    CheckConv -- No --> CreateConv["Create New Conversation in DB (scoped to tenant_id)"]
    CreateConv --> EmptyHist["history = []"]

    CheckConv -- Yes --> QueryConv["SQL: SELECT WHERE id = ? AND tenant_id = ?"]
    QueryConv --> FoundCheck{"Exists & Owned by Tenant?"}
    FoundCheck -- No --> Err404["Return 404 CONVERSATION_NOT_FOUND"]
    FoundCheck -- Yes --> FetchHistory["Fetch Last 10 Messages (Sliding Context Window)"]
    FetchHistory --> FormatHist["Format chronologically for LLM"]

    EmptyHist & FormatHist --> CallLLM["Call LLM Provider (prompt + history)"]
    CallLLM --> SaveTurns["Persist User Prompt & Assistant Answer + Tokens to DB"]
    SaveTurns --> LogJSON["Emit Structured JSON Log (tenant, conv_id, latency, tokens)"]
    LogJSON --> Return200["Return 200 OK (response, conversation_id, tokens)"]
```

---

### 3. Multi-Tenant Auth & Sliding-Window Rate Limiting Flow

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as FastAPI (app/main.py)
    participant Auth as auth.py (verify_api_key)
    participant Limiter as rate_limiter.py (SlidingWindow)
    participant DB as Async Postgres / SQLite
    participant LLM as llm_client.py

    Client->>API: POST /chat with X-API-Key
    API->>Auth: get_tenant_for_api_key(api_key)
    alt Missing or Unknown Key
        Auth-->>Client: 401 Unauthorized
    else Valid Key (secrets.compare_digest)
        Auth->>API: Tenant(client_id, tier, limit)
        API->>Limiter: check_rate_limit(client_id, limit)
        alt Quota Exceeded
            Limiter-->>Client: 429 Too Many Requests (Retry-After)
        else Allowed
            Limiter-->>API: Proceed
            API->>DB: Verify / Create Conversation & Load History
            API->>LLM: generate(prompt, history)
            LLM-->>API: LLMResult(text, tokens)
            API->>DB: Save User + Assistant Messages
            API-->>Client: 200 OK ChatResponse(conversation_id, response, tokens)
        end
    end
```

---

## 📁 Directory Structure & File Map

```text
agentic rag/
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions automated test workflow
├── migrations/
│   ├── env.py                      # Async Alembic migration runner
│   ├── script.py.mako              # Migration template
│   └── versions/
│       └── 001_initial_schema.py   # Initial conversations & messages tables
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI server, routes, DB injection
│   ├── schemas.py                  # Pydantic data contracts
│   ├── logger.py                   # Structured JSON logging
│   ├── db/
│   │   ├── __init__.py
│   │   ├── session.py              # Async SQLAlchemy engine & connection pool
│   │   └── models.py               # Conversation & Message ORM models
│   └── services/
│       ├── __init__.py
│       ├── auth.py                 # Constant-time API key verification
│       ├── rate_limiter.py         # Thread-safe sliding-window limiter
│       ├── conversation_service.py # Multi-turn history & tenant isolation queries
│       ├── prompt_template.py      # Reusable Prompt Templates
│       └── llm_client.py           # Swappable LLM clients with history support
├── tests/
│   ├── __init__.py
│   ├── conftest.py                 # In-memory DB & mock LLM fixtures
│   ├── test_auth_and_ratelimit.py  # 401, 429, tier isolation tests
│   ├── test_conversations.py       # Multi-turn memory & IDOR security tests
│   ├── test_mocked_endpoints.py    # Sync, streaming, structured output tests
│   └── test_chat.py                # Live provider verification suite
├── alembic.ini                     # Alembic configuration
├── .env                            # Secrets & DATABASE_URL config
├── .env.example                    # Template configuration
├── pytest.ini                      # Pytest engine settings
├── requirements.txt                # Production dependencies (SQLAlchemy, asyncpg, alembic)
├── requirements-dev.txt            # Development dependencies (pytest)
└── README.md                       # Master documentation & study guide
```

---

## 🚀 Setup, Migrations & Execution Guide

### 1. Installation
```powershell
cd "agentic rag"
pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Configure Database & Provider (`.env`)
By default, the service runs zero-setup using local async SQLite (`sqlite+aiosqlite:///./conversations.db`). To use PostgreSQL in production, set `DATABASE_URL`:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
LLM_MODEL=gemini-3-flash-preview
LLM_TIMEOUT_SECONDS=30.0

# Production PostgreSQL Connection:
# DATABASE_URL=postgresql+asyncpg://postgres:password@localhost:5432/agentic_rag
```

### 3. Run Database Migrations (Alembic)
Apply schema migrations before starting the server:
```powershell
alembic upgrade head
```

### 4. Start the API Server
```powershell
uvicorn app.main:app --reload --port 8000
```

### 5. Run the Full Test Suite (17 Tests in 0.41s)
```powershell
pytest -v -k "not test_chat.py"
```

---

## 🧪 Testing Multi-Turn Conversations (PowerShell Examples)

### 1. Start a New Conversation (Turn 1)
```powershell
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "X-API-Key: dev-key-123" `
  -H "Content-Type: application/json" `
  -d "{\"message\": \"Hi! My favorite language is Python.\"}"
```
*Note the `"conversation_id"` returned in the JSON response (e.g. `"a1b2c3d4-..."`).*

### 2. Continue the Conversation (Turn 2)
Pass the returned `conversation_id` so the LLM remembers Turn 1:
```powershell
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "X-API-Key: dev-key-123" `
  -H "Content-Type: application/json" `
  -d "{\"message\": \"What is my favorite programming language?\", \"conversation_id\": \"YOUR_CONVERSATION_ID\"}"
```

### 3. Inspect Stored History
```powershell
# List all conversations for your tenant
curl.exe -X GET http://127.0.0.1:8000/conversations -H "X-API-Key: dev-key-123"

# Fetch message history for one conversation
curl.exe -X GET http://127.0.0.1:8000/conversations/YOUR_CONVERSATION_ID -H "X-API-Key: dev-key-123"
```

---

## 🧪 Testing with Postman — Complete Guide

> Open Postman, make sure the server is running (`uvicorn app.main:app --reload --port 8000`), and follow these requests in order.

### Bonus: Swagger UI
Before Postman, visit **http://127.0.0.1:8000/docs** in your browser — it's a live, clickable API playground auto-generated from your code. You can try every endpoint there for free.

---

### Request 1 — Start a Brand-New Conversation (Turn 1)

| Field | Value |
|-------|-------|
| Method | `POST` |
| URL | `http://127.0.0.1:8000/chat` |
| Header | `X-API-Key: dev-key-123` |
| Header | `Content-Type: application/json` |
| Body (raw JSON) | `{"message": "Hi! My favorite language is Python."}` |

**What to look for in the response:**
```json
{
  "conversation_id": "a1b2c3d4-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
  "reply": "...",
  "provider": "mock"
}
```
📌 **Copy the `conversation_id` value — you'll paste it into the next request.**

---

### Request 2 — Continue the Same Conversation (Turn 2 — Memory Test)

| Field | Value |
|-------|-------|
| Method | `POST` |
| URL | `http://127.0.0.1:8000/chat` |
| Header | `X-API-Key: dev-key-123` |
| Header | `Content-Type: application/json` |
| Body (raw JSON) | `{"message": "What is my favorite programming language?", "conversation_id": "PASTE_ID_HERE"}` |

**What to look for:** The LLM should answer "Python" because it remembers Turn 1. This proves the sliding-window context window is working.

---

### Request 3 — List All Conversations for Your Tenant

| Field | Value |
|-------|-------|
| Method | `GET` |
| URL | `http://127.0.0.1:8000/conversations` |
| Header | `X-API-Key: dev-key-123` |

**What to look for:** A JSON array with one entry containing `id`, `title`, `created_at`, `message_count`.

---

### Request 4 — Fetch the Full Message History

| Field | Value |
|-------|-------|
| Method | `GET` |
| URL | `http://127.0.0.1:8000/conversations/PASTE_ID_HERE` |
| Header | `X-API-Key: dev-key-123` |

**What to look for:** The conversation object with a `messages` array — each message has `role` (`user` or `assistant`) and `content`.

---

### Request 5 — Cross-Tenant IDOR Attack (Security Test)

This tests that **Tenant A cannot read Tenant B's conversation**.

Take the `conversation_id` from Request 1 (created by `dev-key-123`) and query it using the **enterprise key**:

| Field | Value |
|-------|-------|
| Method | `GET` |
| URL | `http://127.0.0.1:8000/conversations/PASTE_DEV_KEY_CONV_ID` |
| Header | `X-API-Key: enterprise-key-999` |

**What to look for:** `HTTP 404 Not Found`. Not 403 — 404 is intentional so the attacker can't even confirm the UUID belongs to someone.

---

### Request 6 — Validated Structured Output

| Field | Value |
|-------|-------|
| Method | `POST` |
| URL | `http://127.0.0.1:8000/chat/structured` |
| Header | `X-API-Key: dev-key-123` |
| Header | `Content-Type: application/json` |
| Body (raw JSON) | `{"message": "I love this product! It works perfectly."}` |

**What to look for:** A Pydantic-validated JSON object:
```json
{
  "sentiment": "positive",
  "confidence": 0.95,
  "keywords": ["love", "works perfectly"]
}
```

---

### Request 7 — SSE Streaming

| Field | Value |
|-------|-------|
| Method | `POST` |
| URL | `http://127.0.0.1:8000/chat/stream` |
| Header | `X-API-Key: dev-key-123` |
| Header | `Content-Type: application/json` |
| Body (raw JSON) | `{"message": "Tell me about Python."}` |

**What to look for:** Tokens arriving one by one in the response pane (Postman shows them as a stream). Each line is prefixed with `data:`.

> [!TIP] In Postman, go to **Settings → General** and enable **"Send no-cache header"** so you see real-time streaming rather than a buffered dump.

---

### Request 8 — Auth Test (Missing API Key → 401)

| Field | Value |
|-------|-------|
| Method | `POST` |
| URL | `http://127.0.0.1:8000/chat` |
| Header | *(remove the X-API-Key header entirely)* |
| Body (raw JSON) | `{"message": "Hello"}` |

**What to look for:** `HTTP 401 Unauthorized`.

---

### Request 9 — Rate Limit Test (6th Request → 429)

The `dev-key-123` key allows **5 requests/minute**. Send the same request 6 times quickly:

| Field | Value |
|-------|-------|
| Method | `POST` |
| URL | `http://127.0.0.1:8000/chat` |
| Header | `X-API-Key: dev-key-123` |
| Body (raw JSON) | `{"message": "ping"}` |

Hit **Send** 6 times fast. The **6th request** should return:
```
HTTP 429 Too Many Requests
Retry-After: 60
```

> [!NOTE] In Postman, you can use **Collections → Run** to fire multiple requests in sequence automatically.

---

### Quick Reference Table

| Endpoint | Method | Auth | Purpose |
|----------|--------|------|---------|
| `/chat` | POST | Required | Start or continue a conversation |
| `/chat/stream` | POST | Required | SSE streaming response |
| `/chat/structured` | POST | Required | Pydantic-validated JSON output |
| `/conversations` | GET | Required | List all conversations for your tenant |
| `/conversations/{id}` | GET | Required | Full message history for one conversation |
| `/docs` | GET | None | Swagger UI (browser only) |

---

## 🎯 Enterprise System Design Interview Q&A

### Q1: Why use `pool_pre_ping=True` in SQLAlchemy's async Postgres engine?
> **Answer**: In cloud environments (AWS RDS, Aurora, Kubernetes), network firewalls or database idle timeouts silently close inactive TCP connections sitting inside an application's connection pool. Without `pool_pre_ping=True`, the next user request checks out a dead socket and crashes with `ConnectionResetError`. Pre-pinging sends a lightweight `SELECT 1` health check before checkout, transparently replacing stale connections.

### Q2: Why never rely solely on `Base.metadata.create_all()` in production?
> **Answer**: `create_all()` only creates missing tables—it cannot alter existing tables (adding columns, renaming indexes, backfilling data) without dropping them and losing data. **Alembic** tracks an explicit migration version (`alembic_version` table) so schema upgrades and rollbacks are deterministic, audited, and safe during zero-downtime deployments.

### Q3: How do you prevent Insecure Direct Object Reference (IDOR) in multi-tenant AI chat APIs?
> **Answer**: Never query a conversation solely by `conversation_id` and check permissions afterward in Python, or worse, skip ownership checks altogether. Always bind the authenticated `tenant_id` directly inside the database predicate (`WHERE id = :conv_id AND tenant_id = :tenant_id`), and return `404 Not Found` rather than `403 Forbidden` so attackers cannot even confirm whether a UUID exists for another tenant.
