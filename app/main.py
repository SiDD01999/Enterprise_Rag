import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, List, Union

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ChatStreamRequest,
    ConversationDetailOut,
    ConversationSummaryOut,
    ErrorResponse,
    MessageOut,
    SentimentAnalysisModel,
    StructuredAnalysisRequest,
    StructuredAnalysisResponse,
    TokenUsage,
)
from app.auth.api_keys import Tenant
from app.conversations.service import (
    add_message,
    create_conversation,
    format_history_for_llm,
    get_conversation,
    get_recent_messages,
    list_conversations,
)
from app.auth.rate_limiter import authenticate_and_rate_limit
from app.generation.llm_client import (
    BaseLLMClient,
    LLMClientError,
    LLMTimeoutError,
    StructuredOutputError,
    get_llm_client,
)
from app.generation.prompt_builder import (
    PromptTemplateError,
    SENTIMENT_EXTRACTION_TEMPLATE,
)
from app.logger import log_event, setup_logger
from app.agents.router import router as agents_router
from app.ingestion.router import router as ingestion_router
from app.observability.router import router as observability_router
from app.retrieval.router import router as retrieval_router

# Load environment variables
load_dotenv()

# Initialize structured logger
logger = setup_logger()

# Application-wide LLM client
llm_client: Union[BaseLLMClient, None] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: initialize the LLM client once on startup if not already injected."""
    global llm_client
    try:
        if llm_client is None:
            llm_client = get_llm_client()
        log_event(
            logger,
            level="info",
            event="service_startup",
            provider=llm_client.__class__.__name__,
        )
    except Exception as exc:
        log_event(
            logger,
            level="error",
            event="startup_failure",
            error=str(exc),
        )
        raise exc
    yield


app = FastAPI(
    title="Enterprise AI LLM Service",
    description=(
        "Production-ready FastAPI service with PostgreSQL stored conversations, "
        "API key auth, sliding-window rate limiting, prompt templates, SSE streaming, "
        "and runtime-validated structured outputs."
    ),
    version="1.4.0",
    lifespan=lifespan,
)

# Mount domain routers
app.include_router(agents_router)
app.include_router(ingestion_router)
app.include_router(observability_router)
app.include_router(retrieval_router)


@app.middleware("http")
async def request_tracing_middleware(request: Request, call_next):
    """Propagates or generates X-Request-ID and emits total trace duration headers."""
    trace_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
    request.state.trace_id = trace_id
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = trace_id
    response.headers["X-Trace-Duration-Ms"] = str(duration_ms)
    return response


@app.get("/health", tags=["Health"], summary="Kubernetes liveness probe")
async def health_check():
    """Liveness probe: confirms the FastAPI process is running and responsive."""
    return {"status": "alive", "version": app.version}


@app.get("/ready", tags=["Health"], summary="Kubernetes readiness probe")
async def readiness_check(db: AsyncSession = Depends(get_db)):
    """Readiness probe: verifies DB connectivity and LLM client initialization."""
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "database": "error", "detail": str(exc)},
        )

    if llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "llm_client": "not_initialized"},
        )

    return {
        "status": "ready",
        "database": "ok",
        "llm_client": llm_client.__class__.__name__,
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Normalizes HTTP exceptions into standardized enterprise ErrorResponse format."""
    headers = getattr(exc, "headers", None)
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail, headers=headers)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "HTTP_ERROR", "detail": str(exc.detail)},
        headers=headers,
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        404: {"model": ErrorResponse, "description": "Conversation not found or forbidden"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "LLM provider error"},
        504: {"model": ErrorResponse, "description": "LLM request timeout"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def chat(
    request: ChatRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
):
    """Authenticated, rate-limited, multi-turn chat endpoint persisted to Database."""
    if llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="CLIENT_NOT_INITIALIZED",
                detail="LLM client was not initialized properly.",
            ).model_dump(),
        )

    start_time = time.perf_counter()
    history_dicts = []

    # 1. Resolve or create persistent conversation
    if request.conversation_id:
        conv = await get_conversation(db, request.conversation_id, tenant.client_id)
        if not conv:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content=ErrorResponse(
                    error="CONVERSATION_NOT_FOUND",
                    detail="Conversation does not exist or belongs to another tenant.",
                ).model_dump(),
            )
        # Load sliding context window (last 10 messages)
        recent_msgs = await get_recent_messages(db, conv.id, limit=10)
        history_dicts = format_history_for_llm(recent_msgs)
    else:
        title = request.message[:50] + ("..." if len(request.message) > 50 else "")
        conv = await create_conversation(db, tenant.client_id, title=title)

    try:
        # 2. Generate response with conversation history
        result = await llm_client.generate(
            request.message,
            system_prompt=request.system_prompt,
            history=history_dicts,
        )
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # 3. Persist both user prompt and assistant response
        await add_message(db, conv.id, role="user", content=request.message)
        await add_message(
            db,
            conv.id,
            role="assistant",
            content=result.text,
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        )

        log_event(
            logger,
            level="info",
            event="chat_completion_success",
            endpoint="/chat",
            client_id=tenant.client_id,
            tier=tenant.tier,
            conversation_id=conv.id,
            history_turns=len(history_dicts),
            latency_ms=latency_ms,
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        )

        return ChatResponse(
            response=result.text,
            model=result.model,
            conversation_id=conv.id,
            tokens=TokenUsage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
            ),
        )

    except LLMTimeoutError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        log_event(logger, level="error", event="chat_timeout", client_id=tenant.client_id, latency_ms=latency_ms, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content=ErrorResponse(error="LLM_TIMEOUT", detail=str(exc)).model_dump(),
        )
    except LLMClientError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        log_event(logger, level="error", event="chat_provider_error", client_id=tenant.client_id, latency_ms=latency_ms, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(error="LLM_PROVIDER_ERROR", detail=str(exc)).model_dump(),
        )


@app.get(
    "/conversations",
    response_model=List[ConversationSummaryOut],
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
    },
)
async def get_tenant_conversations(
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
):
    """Lists recent conversations strictly scoped to the authenticated tenant."""
    conversations = await list_conversations(db, tenant_id=tenant.client_id, limit=20)
    return [ConversationSummaryOut.model_validate(c) for c in conversations]


@app.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailOut,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        404: {"model": ErrorResponse, "description": "Conversation not found or forbidden"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
    },
)
async def get_conversation_detail(
    conversation_id: str,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
    db: AsyncSession = Depends(get_db),
):
    """Fetches a conversation and its chronological message history for the authenticated tenant."""
    conv = await get_conversation(db, conversation_id=conversation_id, tenant_id=tenant.client_id)
    if not conv:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(
                error="CONVERSATION_NOT_FOUND",
                detail="Conversation does not exist or belongs to another tenant.",
            ).model_dump(),
        )

    messages = await get_recent_messages(db, conversation_id=conv.id, limit=50)
    return ConversationDetailOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[MessageOut.model_validate(m) for m in messages],
    )


@app.post(
    "/chat/stream",
    responses={
        200: {
            "description": "Server-Sent Events (SSE) stream of token chunks",
            "content": {"text/event-stream": {}},
        },
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Initialization error"},
    },
)
async def chat_stream(
    request: ChatStreamRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
):
    """Authenticated and rate-limited SSE token streaming endpoint."""
    if llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="CLIENT_NOT_INITIALIZED",
                detail="LLM client was not initialized properly.",
            ).model_dump(),
        )

    async def sse_event_generator() -> AsyncIterator[str]:
        start_time = time.perf_counter()
        first_token_recorded = False
        token_count = 0

        try:
            async for token in llm_client.generate_stream(
                request.message, system_prompt=request.system_prompt
            ):
                if not first_token_recorded:
                    ttft_ms = round((time.perf_counter() - start_time) * 1000, 2)
                    log_event(
                        logger,
                        level="info",
                        event="stream_ttft",
                        endpoint="/chat/stream",
                        client_id=tenant.client_id,
                        tier=tenant.tier,
                        ttft_ms=ttft_ms,
                    )
                    first_token_recorded = True

                token_count += 1
                yield f"data: {json.dumps({'event': 'token', 'token': token})}\n\n"

            total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            log_event(
                logger,
                level="info",
                event="stream_completed",
                endpoint="/chat/stream",
                client_id=tenant.client_id,
                tier=tenant.tier,
                total_latency_ms=total_latency_ms,
                emitted_chunks=token_count,
            )
            yield f"data: {json.dumps({'event': 'done', 'latency_ms': total_latency_ms})}\n\n"

        except LLMTimeoutError as exc:
            yield f"data: {json.dumps({'event': 'error', 'error': 'LLM_TIMEOUT', 'detail': str(exc)})}\n\n"
        except LLMClientError as exc:
            yield f"data: {json.dumps({'event': 'error', 'error': 'LLM_PROVIDER_ERROR', 'detail': str(exc)})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'event': 'error', 'error': 'INTERNAL_ERROR', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/chat/structured",
    response_model=StructuredAnalysisResponse,
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
        422: {"model": ErrorResponse, "description": "Template or input validation failure"},
        429: {"model": ErrorResponse, "description": "Tenant rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "Structured output parsing / validation error"},
        504: {"model": ErrorResponse, "description": "LLM request timeout"},
    },
)
async def chat_structured(
    request: StructuredAnalysisRequest,
    tenant: Tenant = Depends(authenticate_and_rate_limit),
):
    """Authenticated and rate-limited structured output extraction endpoint."""
    if llm_client is None:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="CLIENT_NOT_INITIALIZED",
                detail="LLM client was not initialized.",
            ).model_dump(),
        )

    start_time = time.perf_counter()

    try:
        formatted_system, formatted_user = SENTIMENT_EXTRACTION_TEMPLATE.format(
            text=request.text, domain=request.domain
        )

        validated_model, result = await llm_client.generate_structured(
            prompt=formatted_user,
            response_model=SentimentAnalysisModel,
            system_prompt=formatted_system,
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        log_event(
            logger,
            level="info",
            event="structured_output_success",
            endpoint="/chat/structured",
            client_id=tenant.client_id,
            tier=tenant.tier,
            latency_ms=latency_ms,
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        )

        return StructuredAnalysisResponse(
            data=validated_model,
            model=result.model,
            latency_ms=latency_ms,
            tokens=TokenUsage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
            ),
        )

    except PromptTemplateError as exc:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(error="PROMPT_TEMPLATE_ERROR", detail=str(exc)).model_dump(),
        )
    except StructuredOutputError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        log_event(
            logger,
            level="error",
            event="structured_validation_failure",
            client_id=tenant.client_id,
            raw_output=exc.raw_output,
            error=str(exc),
        )
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(
                error="SCHEMA_VALIDATION_ERROR",
                detail=f"{exc} | Raw Output: {exc.raw_output[:200]}",
            ).model_dump(),
        )
    except LLMTimeoutError as exc:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content=ErrorResponse(error="LLM_TIMEOUT", detail=str(exc)).model_dump(),
        )
    except LLMClientError as exc:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content=ErrorResponse(error="LLM_PROVIDER_ERROR", detail=str(exc)).model_dump(),
        )
