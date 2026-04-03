"""Add answer confidence and basis metadata to messages."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "20260403_0002"
down_revision = "20260329_0001"
branch_labels = None
depends_on = None


def _column_names(inspector: sa.Inspector, table_name: str) -> set[str]:
    """Return all column names for a table."""
    return {column["name"] for column in inspector.get_columns(table_name)}


def upgrade() -> None:
    """Add assistant answer metadata columns to persisted messages."""
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    message_columns = _column_names(inspector, "messages")

    if "answer_confidence" not in message_columns:
        op.add_column("messages", sa.Column("answer_confidence", sa.String(length=20), nullable=True))
    if "answer_basis" not in message_columns:
        op.add_column("messages", sa.Column("answer_basis", sa.String(length=20), nullable=True))


def downgrade() -> None:
    """Remove assistant answer metadata columns from persisted messages."""
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    message_columns = _column_names(inspector, "messages")

    if "answer_basis" in message_columns:
        op.drop_column("messages", "answer_basis")
    if "answer_confidence" in message_columns:
        op.drop_column("messages", "answer_confidence")
