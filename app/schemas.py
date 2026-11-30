from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """Incoming request model for chat endpoint."""
    message: str = Field(..., min_length=1, description="Message to send to the LLM")
    system_prompt: Optional[str] = Field(default=None, description="Optional system instruction override")
    conversation_id: Optional[str] = Field(
        default=None, description="Optional existing conversation ID to continue multi-turn chat"
    )


class ChatStreamRequest(BaseModel):
    """Incoming request model for streaming chat endpoint."""
    message: str = Field(..., min_length=1, description="Message to stream from the LLM")
    system_prompt: Optional[str] = Field(default=None, description="Optional system instruction")


class TokenUsage(BaseModel):
    """Token consumption statistics."""
    prompt_tokens: int = Field(default=0, description="Tokens in the prompt")
    completion_tokens: int = Field(default=0, description="Tokens in the generated response")
    total_tokens: int = Field(default=0, description="Total tokens consumed")


class ChatResponse(BaseModel):
    """Outgoing response model returning LLM answer, conversation ID, and metadata."""
    response: str = Field(..., description="LLM generated answer")
    model: str = Field(..., description="Model identifier used")
    conversation_id: str = Field(..., description="Conversation identifier for follow-up turns")
    tokens: TokenUsage = Field(..., description="Token usage breakdown")


class ErrorResponse(BaseModel):
    """Standardized error response model."""
    error: str = Field(..., description="Error category or code")
    detail: str = Field(..., description="Human-readable error details")


# --- Enterprise Structured Output Models ---

class SentimentAnalysisModel(BaseModel):
    """Structured Pydantic model for validated sentiment and intent extraction."""
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        ..., description="Overall detected sentiment"
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0"
    )
    summary: str = Field(
        ..., min_length=3, description="One-sentence executive summary of the feedback"
    )
    key_points: List[str] = Field(
        default_factory=list, description="Extracted bullet points justifying the sentiment"
    )


class StructuredAnalysisRequest(BaseModel):
    """Request payload for structured sentiment analysis."""
    text: str = Field(..., min_length=3, description="Text to analyze")
    domain: str = Field(default="Customer Experience", description="Domain or business unit context")


class StructuredAnalysisResponse(BaseModel):
    """Response returning the validated Pydantic model plus operational metrics."""
    data: SentimentAnalysisModel = Field(..., description="Strictly validated structured data")
    model: str = Field(..., description="Model identifier used")
    latency_ms: float = Field(..., description="End-to-end extraction latency in ms")
    tokens: TokenUsage = Field(..., description="Token consumption metrics")


# --- Stored Conversation & Message Schemas ---

class MessageOut(BaseModel):
    """Serialized message turn stored in database."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    content: str
    model: Optional[str] = None
    total_tokens: int
    created_at: datetime


class ConversationSummaryOut(BaseModel):
    """Serialized conversation summary."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationDetailOut(BaseModel):
    """Full conversation including ordered message history."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[MessageOut] = Field(default_factory=list)
