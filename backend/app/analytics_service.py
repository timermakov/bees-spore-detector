import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from scipy import stats
from sqlalchemy.orm import Session

from app import crud, models
from app.config import get_settings
from app.import_service import serialize_outlier_summary

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bees.config_loader import create_config_manager
from bees.titer import create_calculator_from_config


def _calc_p_value(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    _t, p = stats.ttest_1samp(values, 0)
    return float(p)


def _calc_iqr_outliers(sample_rows: list[models.SampleAnalysis]) -> list[int]:
    if len(sample_rows) < 4:
        return []
    values = np.array([row.titer for row in sample_rows], dtype=float)
    q1 = float(np.percentile(values, 25))
    q3 = float(np.percentile(values, 75))
    iqr = q3 - q1
    if iqr <= 0:
        return []
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return [row.sample_id for row in sample_rows if row.titer < low or row.titer > high]


def _calc_percentile_outliers(
    sample_rows: list[models.SampleAnalysis], percentile_rule: str | None
) -> list[int]:
    if percentile_rule not in {"p90", "p95"}:
        return []
    if len(sample_rows) < 2:
        return []
    percentile = 90 if percentile_rule == "p90" else 95
    values = np.array([row.titer for row in sample_rows], dtype=float)
    threshold = float(np.percentile(values, percentile))
    return [row.sample_id for row in sample_rows if row.titer > threshold]


def _resolve_control_values(db: Session, probe: models.Probe) -> list[float]:
    control_probe = (
        db.query(models.Probe)
        .filter(
            models.Probe.project_id == probe.project_id,
            models.Probe.species_id == probe.species_id,
            models.Probe.is_control.is_(True),
            models.Probe.id != probe.id,
        )
        .first()
    )
    if not control_probe:
        return []
    control_rows = (
        db.query(models.SampleAnalysis)
        .filter(models.SampleAnalysis.probe_id == control_probe.id)
        .order_by(models.SampleAnalysis.id.asc())
        .all()
    )
    return [float(row.titer) for row in control_rows]


def _calc_control_p_value(values: list[float], control_values: list[float]) -> float | None:
    if len(values) < 2 or len(control_values) < 2:
        return _calc_p_value(values)
    _t, p = stats.ttest_ind(values, control_values, equal_var=False)
    return float(p)


def _upsert_sample_analysis(
    db: Session,
    probe_id: int,
    sample_id: int,
    titer: float,
    n_photos: int,
    total_spores: int,
    method: str,
) -> models.SampleAnalysis:
    existing = (
        db.query(models.SampleAnalysis)
        .filter(
            models.SampleAnalysis.probe_id == probe_id,
            models.SampleAnalysis.sample_id == sample_id,
        )
        .first()
    )
    if existing:
        existing.titer = titer
        existing.n_photos = n_photos
        existing.total_spores = total_spores
        existing.method = method
        db.commit()
        db.refresh(existing)
        return existing
    created = models.SampleAnalysis(
        probe_id=probe_id,
        sample_id=sample_id,
        titer=titer,
        n_photos=n_photos,
        total_spores=total_spores,
        method=method,
    )
    db.add(created)
    db.commit()
    db.refresh(created)
    return created


def _set_probe_exclusions(
    db: Session, probe_id: int, excluded_sample_ids: set[int], reason: str
) -> None:
    existing = (
        db.query(models.ProbeExclusion)
        .filter(models.ProbeExclusion.probe_id == probe_id)
        .all()
    )
    by_sample = {row.sample_id: row for row in existing}
    for sample_id, row in by_sample.items():
        row.is_active = sample_id in excluded_sample_ids
        if row.is_active:
            row.reason = reason
    for sample_id in excluded_sample_ids:
        if sample_id in by_sample:
            continue
        db.add(
            models.ProbeExclusion(
                probe_id=probe_id,
                sample_id=sample_id,
                reason=reason,
                is_active=True,
            )
        )
    db.commit()


def analyze_probe(
    db: Session,
    probe_id: int,
    mode: str | None = None,
    percentile_rule: str | None = None,
    excluded_sample_ids: list[int] | None = None,
) -> models.ProbeResult:
    # Lazy import so API startup does not fail if OpenCV libs are missing.
    from bees.spore_analysis_pipeline import count_opencv_contours, opencv_detection_params

    probe = crud.get_by_id(db, models.Probe, probe_id)
    if not probe:
        raise ValueError("Probe not found")

    settings = get_settings()
    method = (mode or settings.analysis_mode).lower()

    config_manager = create_config_manager(ROOT_DIR / "config.yaml")
    titer_calculator = create_calculator_from_config(config_manager)
    params = opencv_detection_params(config_manager)
    excluded = set(excluded_sample_ids or [])

    sample_rows: list[models.SampleAnalysis] = []
    for sample in sorted(probe.samples, key=lambda item: item.id):
        if not sample.images:
            continue
        photo_data: list[tuple[int, int, int]] = []
        total_spores = 0
        for image_row in sample.images:
            image_path = Path(image_row.file_path)
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                from PIL import Image

                image = Image.open(image_path)
                inside, outside = count_opencv_contours(image, params)
                width, height = image.size
                count = len(inside) if titer_calculator.count_inside_square else len(inside) + len(outside)
                photo_data.append((count, width, height))
                total_spores += count
            except Exception:
                continue

        if not photo_data:
            continue
        titer = titer_calculator.calculate_sample_titer(photo_data)
        if titer is None:
            continue
        row = _upsert_sample_analysis(
            db=db,
            probe_id=probe.id,
            sample_id=sample.id,
            titer=float(titer),
            n_photos=len(photo_data),
            total_spores=total_spores,
            method=method,
        )
        sample_rows.append(row)

    if not sample_rows:
        raise ValueError("No images found for probe")

    iqr_outliers = set(_calc_iqr_outliers(sample_rows))
    percentile_outliers = set(_calc_percentile_outliers(sample_rows, percentile_rule))
    merged_outliers = iqr_outliers | percentile_outliers | excluded
    _set_probe_exclusions(
        db=db,
        probe_id=probe.id,
        excluded_sample_ids=merged_outliers,
        reason="percentile" if percentile_outliers else "manual",
    )

    all_titers = [float(row.titer) for row in sample_rows]
    filtered_titers = [
        float(row.titer) for row in sample_rows if row.sample_id not in merged_outliers
    ]
    if not filtered_titers:
        filtered_titers = all_titers

    mean_titer = float(mean(filtered_titers))
    std_before = float(pstdev(all_titers)) if len(all_titers) > 1 else 0.0
    std_titer = float(pstdev(filtered_titers)) if len(filtered_titers) > 1 else 0.0
    p_value = _calc_control_p_value(filtered_titers, _resolve_control_values(db, probe))
    std_delta_ratio = (abs(std_before - std_titer) / std_before) if std_before > 0 else 0.0

    outlier_summary = serialize_outlier_summary(
        iqr_ids=sorted(iqr_outliers),
        percentile_ids=sorted(percentile_outliers),
        std_delta_ratio=std_delta_ratio,
    )
    return crud.upsert_probe_result(
        db=db,
        probe_id=probe_id,
        mean_titer=mean_titer,
        std_titer=std_titer,
        n_measurements=len(filtered_titers),
        p_value=p_value,
        method=method,
        percentile_rule=percentile_rule,
        std_titer_before_filter=std_before,
        std_delta_ratio=std_delta_ratio,
        outlier_summary=outlier_summary,
    )
