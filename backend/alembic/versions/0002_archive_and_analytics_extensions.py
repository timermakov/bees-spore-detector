"""archive and analytics extensions

Revision ID: 0002_archive_analytics_ext
Revises: 0001_init_schema
Create Date: 2026-04-28 03:35:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_archive_analytics_ext"
down_revision: str | None = "0001_init_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("probes", sa.Column("short_name", sa.String(length=120), nullable=True))
    op.add_column("probes", sa.Column("is_control", sa.Boolean(), nullable=False, server_default=sa.false()))

    op.add_column("probe_results", sa.Column("percentile_rule", sa.String(length=20), nullable=True))
    op.add_column("probe_results", sa.Column("std_titer_before_filter", sa.Float(), nullable=True))
    op.add_column("probe_results", sa.Column("std_delta_ratio", sa.Float(), nullable=True))
    op.add_column("probe_results", sa.Column("outlier_summary", sa.Text(), nullable=True))

    op.add_column("model_weights", sa.Column("species_id", sa.Integer(), nullable=True))
    op.add_column("model_weights", sa.Column("group_slug", sa.String(length=120), nullable=True))
    op.create_foreign_key(
        "fk_model_weights_species",
        "model_weights",
        "species",
        ["species_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.create_table(
        "species_aliases",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("species_id", sa.Integer(), nullable=False),
        sa.Column("alias", sa.String(length=255), nullable=False),
        sa.Column("normalized_alias", sa.String(length=255), nullable=False),
        sa.Column("is_common_abbreviation", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["species_id"], ["species.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("species_id", "normalized_alias", name="uq_species_alias_norm"),
    )
    op.create_index(op.f("ix_species_aliases_id"), "species_aliases", ["id"], unique=False)
    op.create_index(
        op.f("ix_species_aliases_normalized_alias"),
        "species_aliases",
        ["normalized_alias"],
        unique=False,
    )

    op.create_table(
        "import_batches",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("archive_name", sa.String(length=255), nullable=False),
        sa.Column("extracted_path", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_import_batches_id"), "import_batches", ["id"], unique=False)

    op.create_table(
        "import_type_mappings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("batch_id", sa.Integer(), nullable=False),
        sa.Column("type_name", sa.String(length=255), nullable=False),
        sa.Column("species_id", sa.Integer(), nullable=True),
        sa.Column("short_name", sa.String(length=120), nullable=True),
        sa.Column("suggested_latin_name", sa.String(length=255), nullable=True),
        sa.Column("control_probe_name", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["batch_id"], ["import_batches.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["species_id"], ["species.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("batch_id", "type_name", name="uq_batch_type_name"),
    )
    op.create_index(op.f("ix_import_type_mappings_id"), "import_type_mappings", ["id"], unique=False)

    op.create_table(
        "sample_analyses",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("probe_id", sa.Integer(), nullable=False),
        sa.Column("sample_id", sa.Integer(), nullable=False),
        sa.Column("titer", sa.Float(), nullable=False),
        sa.Column("n_photos", sa.Integer(), nullable=False),
        sa.Column("total_spores", sa.Integer(), nullable=False),
        sa.Column("method", sa.String(length=100), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["probe_id"], ["probes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["sample_id"], ["samples.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("probe_id", "sample_id", name="uq_sample_analysis_probe_sample"),
    )
    op.create_index(op.f("ix_sample_analyses_id"), "sample_analyses", ["id"], unique=False)

    op.create_table(
        "probe_exclusions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("probe_id", sa.Integer(), nullable=False),
        sa.Column("sample_id", sa.Integer(), nullable=False),
        sa.Column("reason", sa.String(length=50), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["probe_id"], ["probes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["sample_id"], ["samples.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("probe_id", "sample_id", name="uq_probe_exclusion_sample"),
    )
    op.create_index(op.f("ix_probe_exclusions_id"), "probe_exclusions", ["id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_probe_exclusions_id"), table_name="probe_exclusions")
    op.drop_table("probe_exclusions")
    op.drop_index(op.f("ix_sample_analyses_id"), table_name="sample_analyses")
    op.drop_table("sample_analyses")
    op.drop_index(op.f("ix_import_type_mappings_id"), table_name="import_type_mappings")
    op.drop_table("import_type_mappings")
    op.drop_index(op.f("ix_import_batches_id"), table_name="import_batches")
    op.drop_table("import_batches")
    op.drop_index(op.f("ix_species_aliases_normalized_alias"), table_name="species_aliases")
    op.drop_index(op.f("ix_species_aliases_id"), table_name="species_aliases")
    op.drop_table("species_aliases")
    op.drop_constraint("fk_model_weights_species", "model_weights", type_="foreignkey")
    op.drop_column("model_weights", "group_slug")
    op.drop_column("model_weights", "species_id")
    op.drop_column("probe_results", "outlier_summary")
    op.drop_column("probe_results", "std_delta_ratio")
    op.drop_column("probe_results", "std_titer_before_filter")
    op.drop_column("probe_results", "percentile_rule")
    op.drop_column("probes", "is_control")
    op.drop_column("probes", "short_name")
