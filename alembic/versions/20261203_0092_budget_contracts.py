"""budget contracts: a contract worth a sum in all, with no months

contracts.budget_cents: set on a budget contract, what it is worth in all
(the customer uses GPU-hours up to it). contracts.used_cents: how much of
the budget is used so far. Both null on a contract by term.

Revision ID: 20261203_0092
Revises: 20261202_0091
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op

revision = "20261203_0092"
down_revision = "20261202_0091"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("contracts", sa.Column("budget_cents", sa.BigInteger(), nullable=True))
    op.add_column("contracts", sa.Column("used_cents", sa.BigInteger(), nullable=True))


def downgrade() -> None:
    op.drop_column("contracts", "used_cents")
    op.drop_column("contracts", "budget_cents")
