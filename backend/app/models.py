from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def _utcnow() -> datetime:
    """Naive UTC now: DateTime columns hold timezone-naive values."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    projects: Mapped[list["Project"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    user: Mapped["User"] = relationship(back_populates="projects")
    probes: Mapped[list["Probe"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    model_weights: Mapped[list["ModelWeight"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )


class Species(Base):
    __tablename__ = "species"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    latin_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    probes: Mapped[list["Probe"]] = relationship(back_populates="species")
    aliases: Mapped[list["SpeciesAlias"]] = relationship(
        back_populates="species",
        cascade="all, delete-orphan",
    )
    model_weights: Mapped[list["ModelWeight"]] = relationship(
        back_populates="species",
    )
    import_type_mappings: Mapped[list["ImportTypeMapping"]] = relationship(
        back_populates="species",
    )


class Probe(Base):
    __tablename__ = "probes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    species_id: Mapped[int] = mapped_column(ForeignKey("species.id", ondelete="RESTRICT"), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    treatment_type: Mapped[str] = mapped_column(String(100), nullable=False)
    short_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_control: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    project: Mapped["Project"] = relationship(back_populates="probes")
    species: Mapped["Species"] = relationship(back_populates="probes")
    samples: Mapped[list["Sample"]] = relationship(
        back_populates="probe",
        cascade="all, delete-orphan",
    )
    result: Mapped["ProbeResult | None"] = relationship(
        back_populates="probe",
        cascade="all, delete-orphan",
        uselist=False,
    )
    sample_analyses: Mapped[list["SampleAnalysis"]] = relationship(
        back_populates="probe",
        cascade="all, delete-orphan",
    )
    exclusions: Mapped[list["ProbeExclusion"]] = relationship(
        back_populates="probe",
        cascade="all, delete-orphan",
    )

    @property
    def label(self) -> str:
        """Display name: the unique probe name wins over the type short_name."""
        name = (self.name or "").strip()
        return name or self.short_name or f"#{self.id}"

    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_probe_project_name"),)


class Sample(Base):
    __tablename__ = "samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    probe_id: Mapped[int] = mapped_column(ForeignKey("probes.id", ondelete="CASCADE"), nullable=False)
    replicate_label: Mapped[str] = mapped_column(String(100), nullable=False)
    collected_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    probe: Mapped["Probe"] = relationship(back_populates="samples")
    images: Mapped[list["MicroImage"]] = relationship(
        back_populates="sample",
        cascade="all, delete-orphan",
    )
    analyses: Mapped[list["SampleAnalysis"]] = relationship(
        back_populates="sample",
        cascade="all, delete-orphan",
    )
    exclusions: Mapped[list["ProbeExclusion"]] = relationship(
        back_populates="sample",
        cascade="all, delete-orphan",
    )

    __table_args__ = (UniqueConstraint("probe_id", "replicate_label", name="uq_sample_probe_label"),)


class MicroImage(Base):
    __tablename__ = "micro_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    sample: Mapped["Sample"] = relationship(back_populates="images")


class ProbeResult(Base):
    __tablename__ = "probe_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    probe_id: Mapped[int] = mapped_column(ForeignKey("probes.id", ondelete="CASCADE"), unique=True, nullable=False)
    mean_titer: Mapped[float] = mapped_column(Float, nullable=False)
    std_titer: Mapped[float] = mapped_column(Float, nullable=False)
    n_measurements: Mapped[int] = mapped_column(Integer, nullable=False)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    method: Mapped[str] = mapped_column(String(100), nullable=False)
    percentile_rule: Mapped[str | None] = mapped_column(String(20), nullable=True)
    std_titer_before_filter: Mapped[float | None] = mapped_column(Float, nullable=True)
    std_delta_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    outlier_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    probe: Mapped["Probe"] = relationship(back_populates="result")


class ModelWeight(Base):
    __tablename__ = "model_weights"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=True
    )
    species_id: Mapped[int | None] = mapped_column(
        ForeignKey("species.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    group_slug: Mapped[str | None] = mapped_column(String(120), nullable=True)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    project: Mapped["Project | None"] = relationship(back_populates="model_weights")
    species: Mapped["Species | None"] = relationship(back_populates="model_weights")


class SpeciesAlias(Base):
    __tablename__ = "species_aliases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    species_id: Mapped[int] = mapped_column(ForeignKey("species.id", ondelete="CASCADE"), nullable=False)
    alias: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_alias: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    is_common_abbreviation: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    species: Mapped["Species"] = relationship(back_populates="aliases")

    __table_args__ = (UniqueConstraint("species_id", "normalized_alias", name="uq_species_alias_norm"),)


class ImportBatch(Base):
    __tablename__ = "import_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    archive_name: Mapped[str] = mapped_column(String(255), nullable=False)
    extracted_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="previewed")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    project: Mapped["Project"] = relationship()
    type_mappings: Mapped[list["ImportTypeMapping"]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
    )


class ImportTypeMapping(Base):
    __tablename__ = "import_type_mappings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey("import_batches.id", ondelete="CASCADE"), nullable=False)
    type_name: Mapped[str] = mapped_column(String(255), nullable=False)
    species_id: Mapped[int | None] = mapped_column(ForeignKey("species.id", ondelete="SET NULL"), nullable=True)
    short_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    suggested_latin_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    control_probe_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    batch: Mapped["ImportBatch"] = relationship(back_populates="type_mappings")
    species: Mapped["Species | None"] = relationship(back_populates="import_type_mappings")

    __table_args__ = (UniqueConstraint("batch_id", "type_name", name="uq_batch_type_name"),)


class SampleAnalysis(Base):
    __tablename__ = "sample_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    probe_id: Mapped[int] = mapped_column(ForeignKey("probes.id", ondelete="CASCADE"), nullable=False)
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), nullable=False)
    titer: Mapped[float] = mapped_column(Float, nullable=False)
    n_photos: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_spores: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    method: Mapped[str] = mapped_column(String(100), nullable=False, default="opencv")
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    probe: Mapped["Probe"] = relationship(back_populates="sample_analyses")
    sample: Mapped["Sample"] = relationship(back_populates="analyses")

    __table_args__ = (UniqueConstraint("probe_id", "sample_id", name="uq_sample_analysis_probe_sample"),)


class ProbeExclusion(Base):
    __tablename__ = "probe_exclusions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    probe_id: Mapped[int] = mapped_column(ForeignKey("probes.id", ondelete="CASCADE"), nullable=False)
    sample_id: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), nullable=False)
    reason: Mapped[str] = mapped_column(String(50), nullable=False, default="manual")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    probe: Mapped["Probe"] = relationship(back_populates="exclusions")
    sample: Mapped["Sample"] = relationship(back_populates="exclusions")

    __table_args__ = (UniqueConstraint("probe_id", "sample_id", name="uq_probe_exclusion_sample"),)
