"""002_document_chunks

Add documents and document_chunks tables for the ingestion pipeline.

Stage 6: Ingestion Pipeline
  - documents: stores document metadata per tenant
  - document_chunks: stores chunked text with JSON embeddings (VECTOR in Stage 7)

Revision ID: 002
Revises: 001
Create Date: 2026-11-30
"""

from alembic import op
import sqlalchemy as sa

# Alembic revision identifiers
revision: str = "002"
down_revision: str = "001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """
    Create documents and document_chunks tables.

    Design Note on embedding column:
      We use JSON here (compatible with SQLite tests + PostgreSQL).
      In Stage 7, we will add a pgvector VECTOR(768) column via migration 003
      and populate it from these JSON values, then drop the JSON column.
      This staged approach allows zero-downtime migration in production.
    """
    # --- documents table ---
    op.create_table(
        "documents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(100), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("source", sa.String(500), nullable=True),
        sa.Column("total_chunks", sa.Integer, nullable=False, server_default="0"),
        sa.Column("embedding_model", sa.String(100), nullable=False, server_default="mock-embedder-v1"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_documents_tenant_id", "documents", ["tenant_id"])

    # --- document_chunks table ---
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(36),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("tenant_id", sa.String(100), nullable=False),
        sa.Column("chunk_index", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("start_char", sa.Integer, nullable=False, server_default="0"),
        sa.Column("end_char", sa.Integer, nullable=False, server_default="0"),
        sa.Column("embedding", sa.JSON, nullable=True),  # List[float] — VECTOR(768) in Stage 7
        sa.Column("embedding_model", sa.String(100), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"])
    op.create_index("ix_document_chunks_tenant_id", "document_chunks", ["tenant_id"])


def downgrade() -> None:
    """Drop both tables in reverse dependency order (chunks before documents)."""
    op.drop_table("document_chunks")
    op.drop_table("documents")
