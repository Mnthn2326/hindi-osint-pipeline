"""add outlet to raw_posts and post_id, outlet to event_entity_impact

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-12-10 23:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, None] = "c3d4e5f6a7b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("raw_posts", sa.Column("outlet", sa.String(), nullable=True))
    op.create_index(op.f("ix_raw_posts_outlet"), "raw_posts", ["outlet"], unique=False)

    op.add_column("event_entity_impact", sa.Column("post_id", sa.Integer(), nullable=True))
    op.add_column("event_entity_impact", sa.Column("outlet", sa.String(), nullable=True))
    op.create_foreign_key(
        "fk_event_entity_impact_post_id",
        "event_entity_impact",
        "raw_posts",
        ["post_id"],
        ["post_id"],
        ondelete="SET NULL",
    )
    op.create_index(
        op.f("ix_event_entity_impact_post_id"),
        "event_entity_impact",
        ["post_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_event_entity_impact_outlet"),
        "event_entity_impact",
        ["outlet"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_event_entity_impact_outlet"), table_name="event_entity_impact")
    op.drop_index(op.f("ix_event_entity_impact_post_id"), table_name="event_entity_impact")
    op.drop_constraint("fk_event_entity_impact_post_id", "event_entity_impact", type_="foreignkey")
    op.drop_column("event_entity_impact", "outlet")
    op.drop_column("event_entity_impact", "post_id")
    op.drop_index(op.f("ix_raw_posts_outlet"), table_name="raw_posts")
    op.drop_column("raw_posts", "outlet")
