from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Conversation, Message


async def create_conversation(
    db: AsyncSession, tenant_id: str, title: str = "New Conversation"
) -> Conversation:
    """Creates and persists a new conversation scoped to a tenant."""
    conv = Conversation(tenant_id=tenant_id, title=title[:250])
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return conv


async def get_conversation(
    db: AsyncSession, conversation_id: str, tenant_id: str
) -> Optional[Conversation]:
    """Retrieves a conversation only if it belongs to the requesting tenant.
    
    Enterprise Security Principle:
    Always filter by tenant_id inside the SQL query itself to prevent IDOR
    (Insecure Direct Object Reference) and cross-tenant data leaks.
    """
    stmt = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.tenant_id == tenant_id,
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def list_conversations(
    db: AsyncSession, tenant_id: str, limit: int = 20
) -> List[Conversation]:
    """Lists recent conversations belonging to the requesting tenant."""
    stmt = (
        select(Conversation)
        .where(Conversation.tenant_id == tenant_id)
        .order_by(desc(Conversation.updated_at))
        .limit(limit)
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_recent_messages(
    db: AsyncSession, conversation_id: str, limit: int = 10
) -> List[Message]:
    """Fetches the most recent N messages in chronological order (Sliding Context Window)."""
    # Subquery / reverse fetch to get latest N, then reverse in Python for chronological order
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(desc(Message.created_at))
        .limit(limit)
    )
    result = await db.execute(stmt)
    messages = list(result.scalars().all())
    messages.reverse()
    return messages


def format_history_for_llm(messages: List[Message]) -> List[Dict[str, str]]:
    """Converts ORM Message models into provider-agnostic role/content dicts."""
    return [{"role": msg.role, "content": msg.content} for msg in messages]


async def add_message(
    db: AsyncSession,
    conversation_id: str,
    role: str,
    content: str,
    model: Optional[str] = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
) -> Message:
    """Persists a new message turn and updates the parent conversation's timestamp.

    Guarantees monotonic `created_at` ordering per conversation so fast back-to-back
    inserts (e.g. user + assistant within the same millisecond) never tie in SQL ORDER BY.
    """
    now = datetime.now(timezone.utc)
    last_stmt = (
        select(Message.created_at)
        .where(Message.conversation_id == conversation_id)
        .order_by(desc(Message.created_at))
        .limit(1)
    )
    last_ts = (await db.execute(last_stmt)).scalar_one_or_none()
    if last_ts is not None:
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)
        if now <= last_ts:
            now = last_ts + timedelta(microseconds=1)

    msg = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        created_at=now,
    )
    db.add(msg)

    # Touch conversation updated_at timestamp
    stmt = select(Conversation).where(Conversation.id == conversation_id)
    res = await db.execute(stmt)
    conv = res.scalar_one_or_none()
    if conv:
        conv.updated_at = datetime.now(timezone.utc)

    await db.commit()
    await db.refresh(msg)
    return msg
