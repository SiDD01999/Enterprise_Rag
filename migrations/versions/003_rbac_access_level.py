"""003_rbac_access_level

Add access_level column to documents and document_chunks for pre-retrieval RBAC.

Stage 8: Multi-Tenancy & RBAC
  - access_level: 'public' | 'internal' | 'confidential' (default 'internal')

Revision ID: 003
Revises: 002
Create Date: 2026-11-30
"""

from alembic import op
import sqlalchemy as sa

revision: str = "003"
down_revision: str = "002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("access_level", sa.String(30), nullable=False, server_default="internal"),
    )
    op.create_index("ix_documents_access_level", "documents", ["access_level"])

    op.add_column(
        "document_chunks",
        sa.Column("access_level", sa.String(30), nullable=False, server_default="internal"),
    )
    op.create_index("ix_document_chunks_access_level", "document_chunks", ["access_level"])


def downgrade() -> None:
    op.drop_index("ix_document_chunks_access_level", table_name="document_chunks")
    op.drop_column("document_chunks", "access_level")
    op.drop_index("ix_documents_access_level", table_name="documents")
    op.drop_column("documents", "access_level")
