"""add pipeline_runs table and query indexes

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-11-30 21:02:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(op.f("ix_raw_posts_source_type"), "raw_posts", ["source_type"], unique=False)
    op.create_index(
        "ix_event_entity_impact_event_entity",
        "event_entity_impact",
        ["event_id", "entity_id"],
        unique=False,
    )
    op.create_table(
        "pipeline_runs",
        sa.Column("run_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index(op.f("ix_pipeline_runs_state"), "pipeline_runs", ["state"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_pipeline_runs_state"), table_name="pipeline_runs")
    op.drop_table("pipeline_runs")
    op.drop_index("ix_event_entity_impact_event_entity", table_name="event_entity_impact")
    op.drop_index(op.f("ix_raw_posts_source_type"), table_name="raw_posts")
