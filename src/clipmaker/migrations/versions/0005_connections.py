"""connected social accounts with encrypted tokens (M8, D-056)

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-18 02:00:00
"""
from alembic import op
import sqlalchemy as sa


revision = '0005'
down_revision = '0004'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'connections',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('owner', sa.String(length=64), nullable=False),
        sa.Column('platform', sa.String(length=32), nullable=False),
        sa.Column('account', sa.String(length=255), nullable=False),
        sa.Column('tokens', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('owner', 'platform', name='uq_connections_owner_platform'),
    )
    op.create_index('ix_connections_owner', 'connections', ['owner'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_connections_owner', table_name='connections')
    op.drop_table('connections')
