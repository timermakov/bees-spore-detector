import json
import re
import shutil
import zipfile
from pathlib import Path

from sqlalchemy.orm import Session

from app import crud, models

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
CONTROL_NAMES = {"control", "контроль", "ctrl", "контр"}


def normalize_alias(value: str) -> str:
    lowered = value.lower().strip()
    return re.sub(r"[^a-zа-я0-9]+", "", lowered)


def is_common_or_full_name(short_name: str, latin_name: str | None) -> bool:
    if not short_name:
        return False
    if latin_name and short_name.strip().lower() == latin_name.strip().lower():
        return True
    common_pattern = re.compile(r"^[A-ZА-Я]\.\s*[a-zа-я\-]+$")
    return bool(common_pattern.match(short_name.strip()))


def suggest_short_name(short_name: str, latin_name: str | None) -> str | None:
    if not latin_name:
        return None
    if is_common_or_full_name(short_name, latin_name):
        return latin_name
    parts = latin_name.split()
    if len(parts) < 2:
        return latin_name
    return f"{parts[0][0]}. {parts[1]}"


def _safe_extract_zip(archive_path: Path, target_dir: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = target_dir / member.filename
            resolved = member_path.resolve()
            if not str(resolved).startswith(str(target_dir.resolve())):
                raise ValueError(f"Invalid archive entry path: {member.filename}")
        zf.extractall(target_dir)


def _normalized_hierarchy_root(extracted_root: Path) -> Path:
    """Archives often carry one or more wrapper folders at the root
    (e.g. Project/<type>/<probe>/<sample>/img.jpg). The expected hierarchy is
    three levels below the root, so strip wrapper components until the image
    directories sit exactly three levels deep. Mixed-depth trees are left
    untouched — the preview will report them."""
    image_dirs = {
        path.parent
        for path in extracted_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if not image_dirs:
        return extracted_root

    depths = {len(d.relative_to(extracted_root).parts) for d in image_dirs}
    min_depth = min(depths)
    shift = min_depth - 3
    if shift <= 0:
        return extracted_root

    normalized: set[tuple[str, ...]] = set()
    for image_dir in image_dirs:
        parts = image_dir.relative_to(extracted_root).parts
        normalized.add(parts[:shift])
    if len(normalized) != 1:
        return extracted_root  # several wrapper chains — do not guess

    wrapper = Path(*next(iter(normalized)))
    return extracted_root / wrapper


def _build_hierarchy_preview(extracted_root: Path) -> tuple[dict[str, dict[str, list[str]]], list[str]]:
    extracted_root = _normalized_hierarchy_root(extracted_root)
    preview: dict[str, dict[str, list[str]]] = {}
    errors: list[str] = []
    type_dirs = [item for item in sorted(extracted_root.iterdir()) if item.is_dir()]

    if not type_dirs:
        errors.append("Archive root does not contain top-level type folders")
        return preview, errors

    for type_dir in type_dirs:
        probes: dict[str, list[str]] = {}
        probe_dirs = [item for item in sorted(type_dir.iterdir()) if item.is_dir()]
        if not probe_dirs:
            errors.append(f"Type '{type_dir.name}' has no probe folders")
            continue
        for probe_dir in probe_dirs:
            sample_names: list[str] = []
            sample_dirs = [item for item in sorted(probe_dir.iterdir()) if item.is_dir()]
            if not sample_dirs:
                errors.append(f"Probe '{type_dir.name}/{probe_dir.name}' has no sample folders")
                continue
            for sample_dir in sample_dirs:
                images = [
                    path
                    for path in sorted(sample_dir.iterdir())
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ]
                if not images:
                    errors.append(
                        f"Sample '{type_dir.name}/{probe_dir.name}/{sample_dir.name}' has no image files"
                    )
                    continue
                sample_names.append(sample_dir.name)
            probes[probe_dir.name] = sample_names
        preview[type_dir.name] = probes
    return preview, errors


def preview_archive_import(
    db: Session,
    project_id: int,
    archive: bytes,
    archive_filename: str,
    uploads_root: Path,
) -> tuple[models.ImportBatch, dict[str, dict[str, list[str]]], list[str]]:
    crud.get_by_id(db, models.Project, project_id) or (_ for _ in ()).throw(ValueError("Project not found"))

    imports_root = uploads_root / "imports"
    imports_root.mkdir(parents=True, exist_ok=True)
    archive_id = f"batch_{project_id}_{Path(archive_filename).stem}_{len(archive)}"
    archive_dir = imports_root / archive_id
    if archive_dir.exists():
        shutil.rmtree(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)

    archive_path = archive_dir / Path(archive_filename).name
    archive_path.write_bytes(archive)

    extracted_dir = archive_dir / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(archive_path, extracted_dir)
    preview, validation_errors = _build_hierarchy_preview(extracted_dir)

    batch = crud.create_item(
        db,
        models.ImportBatch,
        {
            "project_id": project_id,
            "archive_name": Path(archive_filename).name,
            "extracted_path": str(extracted_dir.resolve()),
            "status": "previewed",
        },
    )

    for type_name in sorted(preview.keys()):
        crud.create_item(
            db,
            models.ImportTypeMapping,
            {
                "batch_id": batch.id,
                "type_name": type_name,
            },
        )
    return batch, preview, validation_errors


def apply_import_mappings(
    db: Session,
    batch: models.ImportBatch,
    mappings: list[dict],
) -> models.ImportBatch:
    extracted_root = _normalized_hierarchy_root(Path(batch.extracted_path))
    if not extracted_root.exists():
        raise ValueError("Extracted archive path is not available")

    for raw in mappings:
        mapping_row = (
            db.query(models.ImportTypeMapping)
            .filter(
                models.ImportTypeMapping.batch_id == batch.id,
                models.ImportTypeMapping.type_name == raw["type_name"],
            )
            .first()
        )
        if not mapping_row:
            raise ValueError(f"Unknown type mapping: {raw['type_name']}")

        species = crud.get_by_id(db, models.Species, raw["species_id"])
        if not species:
            raise ValueError(f"Species not found: {raw['species_id']}")

        short_name = raw["short_name"].strip()
        suggested = suggest_short_name(short_name, species.latin_name)
        control_probe_name = raw.get("control_probe_name")

        mapping_row.species_id = species.id
        mapping_row.short_name = short_name
        mapping_row.suggested_latin_name = suggested
        mapping_row.control_probe_name = control_probe_name

        normalized = normalize_alias(short_name)
        alias = (
            db.query(models.SpeciesAlias)
            .filter(
                models.SpeciesAlias.species_id == species.id,
                models.SpeciesAlias.normalized_alias == normalized,
            )
            .first()
        )
        if not alias:
            db.add(
                models.SpeciesAlias(
                    species_id=species.id,
                    alias=short_name,
                    normalized_alias=normalized,
                    is_common_abbreviation=is_common_or_full_name(short_name, species.latin_name),
                )
            )

        type_dir = extracted_root / raw["type_name"]
        if not type_dir.exists():
            raise ValueError(f"Type folder missing in extracted archive: {raw['type_name']}")

        for probe_dir in sorted([item for item in type_dir.iterdir() if item.is_dir()]):
            probe_name = probe_dir.name
            probe_is_control = probe_name.lower().strip() in CONTROL_NAMES
            if control_probe_name and probe_name == control_probe_name:
                probe_is_control = True
            probe = (
                db.query(models.Probe)
                .filter(
                    models.Probe.project_id == batch.project_id,
                    models.Probe.name == probe_name,
                )
                .first()
            )
            if not probe:
                probe = models.Probe(
                    project_id=batch.project_id,
                    species_id=species.id,
                    name=probe_name,
                    treatment_type="control" if probe_is_control else "treatment",
                    # Per-probe short name: the raw short_name marks the whole
                    # type and would repeat across probes of the same species.
                    short_name=f"{short_name}-{probe_name}",
                    is_control=probe_is_control,
                    notes=f"Imported from archive batch {batch.id}",
                )
                db.add(probe)
                db.flush()
            for sample_dir in sorted([item for item in probe_dir.iterdir() if item.is_dir()]):
                sample = (
                    db.query(models.Sample)
                    .filter(
                        models.Sample.probe_id == probe.id,
                        models.Sample.replicate_label == sample_dir.name,
                    )
                    .first()
                )
                if not sample:
                    sample = models.Sample(probe_id=probe.id, replicate_label=sample_dir.name)
                    db.add(sample)
                    db.flush()

                for image_path in sorted(
                    p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    exists = (
                        db.query(models.MicroImage)
                        .filter(
                            models.MicroImage.sample_id == sample.id,
                            models.MicroImage.file_path == str(image_path.resolve()),
                        )
                        .first()
                    )
                    if exists:
                        continue
                    db.add(
                        models.MicroImage(
                            sample_id=sample.id,
                            filename=image_path.name,
                            file_path=str(image_path.resolve()),
                        )
                    )

    batch.status = "applied"
    db.commit()
    db.refresh(batch)
    return batch


def serialize_outlier_summary(iqr_ids: list[int], percentile_ids: list[int], std_delta_ratio: float) -> str:
    return json.dumps(
        {
            "iqrOutliers": iqr_ids,
            "percentileOutliers": percentile_ids,
            "stdDeltaRatio": std_delta_ratio,
        },
        ensure_ascii=True,
    )
