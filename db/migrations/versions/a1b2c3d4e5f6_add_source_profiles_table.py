"""add source_profiles table

Revision ID: a1b2c3d4e5f6
Revises: 83289a9e010a
Create Date: 2026-11-30 18:26:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, None] = '83289a9e010a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'source_profiles',
        sa.Column('outlet', sa.String(), nullable=False),
        sa.Column('trust_score', sa.Float(), nullable=False, server_default='0.5'),
        sa.Column('status', sa.String(), nullable=False, server_default='watchlist'),
        sa.Column('total_claims', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('drift_incidents', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('last_updated', sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint('outlet'),
    )
    op.create_index(op.f('ix_source_profiles_status'), 'source_profiles', ['status'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_source_profiles_status'), table_name='source_profiles')
    op.drop_table('source_profiles')
