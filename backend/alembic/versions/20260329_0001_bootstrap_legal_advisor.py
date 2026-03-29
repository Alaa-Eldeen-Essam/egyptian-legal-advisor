"""Bootstrap legal advisor schema and add legal branch indexes."""

from __future__ import annotations

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa


revision = "20260329_0001"
down_revision = None
branch_labels = None
depends_on = None


def _table_exists(inspector: sa.Inspector, table_name: str) -> bool:
    """Return whether a table already exists."""
    return table_name in inspector.get_table_names()


def _column_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    """Return all column names for a table."""
    return {column["name"] for column in inspector.get_columns(table_name)}


def _index_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    """Return all index names for a table."""
    return {index["name"] for index in inspector.get_indexes(table_name)}


def upgrade() -> None:
    """Apply the base schema and legal-branch additions."""
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    inspector = sa.inspect(bind)

    if not _table_exists(inspector, "conversations"):
        op.create_table(
            "conversations",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("title", sa.String(length=255), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )

    if not _table_exists(inspector, "documents"):
        op.create_table(
            "documents",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("filename", sa.String(length=255), nullable=False),
            sa.Column("title", sa.String(length=255), nullable=False),
            sa.Column("mime_type", sa.String(length=120), nullable=False),
            sa.Column("source_kind", sa.String(length=20), nullable=False),
            sa.Column("source_url", sa.String(length=2000), nullable=True),
            sa.Column("legal_branch", sa.String(length=50), nullable=False, server_default="general"),
            sa.Column("extraction_mode", sa.String(length=20), nullable=False, server_default="native"),
            sa.Column("page_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("metadata_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )

    if not _table_exists(inspector, "messages"):
        op.create_table(
            "messages",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("conversation_id", sa.Integer(), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
            sa.Column("role", sa.String(length=20), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("provider", sa.String(length=50), nullable=True),
            sa.Column("model_key", sa.String(length=120), nullable=True),
            sa.Column("retrieval_mode", sa.String(length=20), nullable=True),
            sa.Column("citations_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )

    if not _table_exists(inspector, "chunks"):
        op.create_table(
            "chunks",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("document_id", sa.Integer(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
            sa.Column("chunk_index", sa.Integer(), nullable=False),
            sa.Column("text", sa.Text(), nullable=False),
            sa.Column("embedding", Vector(1024), nullable=False),
            sa.Column("page", sa.Integer(), nullable=True),
            sa.Column("legal_branch", sa.String(length=50), nullable=False, server_default="general"),
            sa.Column("article_number", sa.String(length=50), nullable=True),
            sa.Column("law_number", sa.String(length=50), nullable=True),
            sa.Column("law_year", sa.String(length=10), nullable=True),
            sa.Column("court", sa.String(length=120), nullable=True),
            sa.Column("metadata_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunk_index"),
        )

    if not _table_exists(inspector, "web_cache_entries"):
        op.create_table(
            "web_cache_entries",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("url", sa.String(length=2000), nullable=False, unique=True),
            sa.Column("title", sa.String(length=500), nullable=True),
            sa.Column("domain", sa.String(length=255), nullable=False),
            sa.Column("extracted_text", sa.Text(), nullable=False),
            sa.Column("content_hash", sa.String(length=128), nullable=False),
            sa.Column("metadata_json", sa.JSON(), nullable=True),
            sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        )

    inspector = sa.inspect(bind)

    if _table_exists(inspector, "documents"):
        document_columns = _column_names(inspector, "documents")
        if "legal_branch" not in document_columns:
            op.add_column(
                "documents",
                sa.Column("legal_branch", sa.String(length=50), nullable=False, server_default="general"),
            )
        if "ix_documents_legal_branch" not in _index_names(inspector, "documents"):
            op.create_index("ix_documents_legal_branch", "documents", ["legal_branch"])

    inspector = sa.inspect(bind)
    if _table_exists(inspector, "chunks"):
        chunk_columns = _column_names(inspector, "chunks")
        if "legal_branch" not in chunk_columns:
            op.add_column(
                "chunks",
                sa.Column("legal_branch", sa.String(length=50), nullable=False, server_default="general"),
            )
        if "ix_chunks_legal_branch" not in _index_names(inspector, "chunks"):
            op.create_index("ix_chunks_legal_branch", "chunks", ["legal_branch"])


def downgrade() -> None:
    """Best-effort downgrade for the legal advisor bootstrap revision."""
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if _table_exists(inspector, "chunks") and "ix_chunks_legal_branch" in _index_names(inspector, "chunks"):
        op.drop_index("ix_chunks_legal_branch", table_name="chunks")
    if _table_exists(inspector, "documents") and "ix_documents_legal_branch" in _index_names(inspector, "documents"):
        op.drop_index("ix_documents_legal_branch", table_name="documents")

    inspector = sa.inspect(bind)
    if _table_exists(inspector, "chunks") and "legal_branch" in _column_names(inspector, "chunks"):
        op.drop_column("chunks", "legal_branch")
    if _table_exists(inspector, "documents") and "legal_branch" in _column_names(inspector, "documents"):
        op.drop_column("documents", "legal_branch")
