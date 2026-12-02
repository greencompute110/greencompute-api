"""treasury_buybacks.kind and origin: alpha transferred in counts too

A treasury buyback is alpha that comes to the treasury wallet: bought by the
wallet with TAO ("bought"), or bought elsewhere and sent to it
("transferred", with the wallet it came from in `origin`).

Revision ID: 20261202_0090
Revises: 20261201_0089
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op

revision = "20261202_0090"
down_revision = "20261201_0089"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("treasury_buybacks", sa.Column("kind", sa.String(16), nullable=False, server_default="bought"))
    op.add_column("treasury_buybacks", sa.Column("origin", sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column("treasury_buybacks", "origin")
    op.drop_column("treasury_buybacks", "kind")
