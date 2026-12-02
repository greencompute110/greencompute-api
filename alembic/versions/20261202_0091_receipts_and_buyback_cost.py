"""revenue_receipts, and the purchase behind a treasury transfer in

revenue_receipts: every payment that arrived on chain at a billing wallet,
valued in US dollars at the price of that moment. The revenue report's
crypto figures are read from it, so they can be checked against the wallets.

treasury_buybacks: the purchase behind alpha that was transferred in (the
day it was bought, the TAO it cost, its transactions), and the contract a
buyback was made from.

Revision ID: 20261202_0091
Revises: 20261202_0090
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op

revision = "20261202_0091"
down_revision = "20261202_0090"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "revenue_receipts",
        sa.Column("receipt_id", sa.String(300), primary_key=True),
        sa.Column("currency", sa.String(32), nullable=False),
        sa.Column("tx_hash", sa.String(256), nullable=True),
        sa.Column("counterparty", sa.String(128), nullable=True),
        sa.Column("wallet", sa.String(256), nullable=False),
        sa.Column("amount_raw", sa.BigInteger(), nullable=False),
        sa.Column("decimals", sa.Integer(), nullable=False),
        sa.Column("block_number", sa.BigInteger(), nullable=True),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("usd_price", sa.Float(), nullable=True),
        sa.Column("usd_cents", sa.BigInteger(), nullable=True),
        sa.Column("source", sa.String(16), nullable=False, server_default="watcher"),
        sa.Column("user_id", sa.String(64), nullable=True),
        sa.Column("excluded", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_revenue_receipts_currency", "revenue_receipts", ["currency"])
    op.create_index("ix_revenue_receipts_tx_hash", "revenue_receipts", ["tx_hash"])
    op.create_index("ix_revenue_receipts_received_at", "revenue_receipts", ["received_at"])
    op.create_index("ix_revenue_receipts_user_id", "revenue_receipts", ["user_id"])
    op.add_column("treasury_buybacks", sa.Column("purchased_on", sa.Date(), nullable=True))
    op.add_column("treasury_buybacks", sa.Column("cost_tao_rao", sa.BigInteger(), nullable=True))
    op.add_column("treasury_buybacks", sa.Column("purchase_tx", sa.String(300), nullable=True))
    op.add_column("treasury_buybacks", sa.Column("contract_id", sa.String(64), nullable=True))
    op.create_index("ix_treasury_buybacks_contract_id", "treasury_buybacks", ["contract_id"])


def downgrade() -> None:
    op.drop_index("ix_treasury_buybacks_contract_id", table_name="treasury_buybacks")
    op.drop_column("treasury_buybacks", "contract_id")
    op.drop_column("treasury_buybacks", "purchase_tx")
    op.drop_column("treasury_buybacks", "cost_tao_rao")
    op.drop_column("treasury_buybacks", "purchased_on")
    op.drop_index("ix_revenue_receipts_user_id", table_name="revenue_receipts")
    op.drop_index("ix_revenue_receipts_received_at", table_name="revenue_receipts")
    op.drop_index("ix_revenue_receipts_tx_hash", table_name="revenue_receipts")
    op.drop_index("ix_revenue_receipts_currency", table_name="revenue_receipts")
    op.drop_table("revenue_receipts")
