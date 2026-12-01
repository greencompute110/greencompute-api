"""treasury_buybacks: SN110 alpha the treasury wallet bought and keeps

One row per purchase: read from the chain by the deposit watcher (an
add-stake by the treasury wallet on our subnet) or entered by staff with its
transaction. The revenue page's "Treasury buyback" is their sum.

Revision ID: 20261201_0088
Revises: 20261127_0087
Create Date: 2026-12-01
"""
import sqlalchemy as sa
from alembic import op

revision = "20261201_0088"
down_revision = "20261127_0087"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "treasury_buybacks",
        sa.Column("buyback_id", sa.String(96), primary_key=True),
        sa.Column("netuid", sa.Integer(), nullable=False),
        sa.Column("wallet", sa.String(64), nullable=False),
        sa.Column("hotkey", sa.String(64), nullable=True),
        sa.Column("source", sa.String(8), nullable=False),
        sa.Column("bought_on", sa.Date(), nullable=False),
        sa.Column("block_number", sa.BigInteger(), nullable=True),
        sa.Column("tx_hash", sa.String(128), nullable=True),
        sa.Column("tao_rao", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("alpha_rao", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("usd_cents", sa.BigInteger(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_by", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_treasury_buybacks_wallet", "treasury_buybacks", ["wallet"])
    op.create_index("ix_treasury_buybacks_bought_on", "treasury_buybacks", ["bought_on"])


def downgrade() -> None:
    op.drop_index("ix_treasury_buybacks_bought_on", table_name="treasury_buybacks")
    op.drop_index("ix_treasury_buybacks_wallet", table_name="treasury_buybacks")
    op.drop_table("treasury_buybacks")
