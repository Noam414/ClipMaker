"""posts of clips to connected accounts (M8 part 2, D-058)

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-19 02:00:00
"""
from alembic import op
import sqlalchemy as sa


revision = '0006'
down_revision = '0005'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'posts',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('owner', sa.String(length=64), nullable=False),
        sa.Column('clip_id', sa.Integer(), nullable=False),
        sa.Column('platform', sa.String(length=32), nullable=False),
        sa.Column('title', sa.String(length=255), nullable=False),
        sa.Column('privacy', sa.String(length=16), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('progress', sa.Float(), nullable=False),
        sa.Column('remote_id', sa.String(length=64), nullable=False),
        sa.Column('url', sa.String(length=255), nullable=False),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('finished_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_posts_owner', 'posts', ['owner'], unique=False)
    op.create_index('ix_posts_clip_id', 'posts', ['clip_id'], unique=False)
    op.create_index('ix_posts_created_at', 'posts', ['created_at'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_posts_created_at', table_name='posts')
    op.drop_index('ix_posts_clip_id', table_name='posts')
    op.drop_index('ix_posts_owner', table_name='posts')
    op.drop_table('posts')
