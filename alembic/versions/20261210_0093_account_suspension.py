"""account suspension: staff can close an account's API access

users.suspended_at: when staff suspended the account (null: not suspended).
users.suspended_reason: the reason staff gave, for staff.
users.suspended_notified_at: when the account was emailed about it.

Revision ID: 20261210_0093
Revises: 20261203_0092
Create Date: 2026-12-10
"""
import sqlalchemy as sa
from alembic import op

revision = "20261210_0093"
down_revision = "20261203_0092"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("suspended_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("users", sa.Column("suspended_reason", sa.String(length=255), nullable=True))
    op.add_column("users", sa.Column("suspended_notified_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "suspended_notified_at")
    op.drop_column("users", "suspended_reason")
    op.drop_column("users", "suspended_at")
