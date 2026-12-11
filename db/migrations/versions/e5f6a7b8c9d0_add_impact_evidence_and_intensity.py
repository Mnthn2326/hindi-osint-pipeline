"""add evidence_sentence, sentiment_score, context_mode to event_entity_impact

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-12-10 23:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e5f6a7b8c9d0"
down_revision: Union[str, None] = "d4e5f6a7b8c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("event_entity_impact", sa.Column("sentiment_score", sa.Float(), nullable=True))
    op.add_column("event_entity_impact", sa.Column("evidence_sentence", sa.Text(), nullable=True))
    op.add_column("event_entity_impact", sa.Column("context_mode", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("event_entity_impact", "context_mode")
    op.drop_column("event_entity_impact", "evidence_sentence")
    op.drop_column("event_entity_impact", "sentiment_score")
