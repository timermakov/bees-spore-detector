from pathlib import Path

from sqlalchemy.orm import Session

from app import models


def resolve_weight_path(
    db: Session,
    *,
    species_id: int | None,
    project_id: int | None,
    explicit_path: str | None = None,
    fallback_path: str | None = None,
) -> tuple[str | None, str]:
    if explicit_path:
        return explicit_path, "explicit"

    query = db.query(models.ModelWeight).filter(models.ModelWeight.is_active.is_(True))
    if species_id is not None:
        species_weight = (
            query.filter(models.ModelWeight.species_id == species_id)
            .order_by(models.ModelWeight.id.desc())
            .first()
        )
        if species_weight:
            return species_weight.path, "species"

    if project_id is not None:
        project_weight = (
            query.filter(models.ModelWeight.project_id == project_id)
            .order_by(models.ModelWeight.id.desc())
            .first()
        )
        if project_weight:
            return project_weight.path, "project"

    if fallback_path:
        return fallback_path, "config"
    return None, "none"


def ensure_weights_catalog_path(group_slug: str) -> str:
    normalized = group_slug.strip().lower().replace(" ", "_")
    return str(Path("models") / "weights" / normalized / "weights" / "best.pt")
