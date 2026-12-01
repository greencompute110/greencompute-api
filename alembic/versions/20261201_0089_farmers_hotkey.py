"""farmers.hotkey: a provider's own miner hotkey on the subnet

The hotkey that writes the provider's GPU capacity on chain (a "proxy
miner"); the validator audits that commitment against the provider's
machines and contracts. Nullable and unique: a hotkey is one provider's.

Revision ID: 20261201_0089
Revises: 20261201_0088
Create Date: 2026-12-01
"""
import sqlalchemy as sa
from alembic import op

revision = "20261201_0089"
down_revision = "20261201_0088"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_context().dialect.name == "postgresql":
        op.execute("SET LOCAL lock_timeout = '5s'")
    # A nullable column and a unique index: catalog-only on Postgres, and
    # any number of providers may have no hotkey.
    op.add_column("farmers", sa.Column("hotkey", sa.String(64), nullable=True))
    op.create_index("uq_farmers_hotkey", "farmers", ["hotkey"], unique=True)


def downgrade() -> None:
    op.drop_index("uq_farmers_hotkey", table_name="farmers")
    op.drop_column("farmers", "hotkey")
