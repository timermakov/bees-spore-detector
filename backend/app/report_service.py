import zipfile
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app import models
from bees.reporting import ReportManager


def _safe_probe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in name).strip("_")


def generate_probe_reports(db: Session, probe_id: int, output_root: Path) -> Path:
    probe = db.query(models.Probe).filter(models.Probe.id == probe_id).first()
    if not probe:
        raise ValueError("Probe not found")

    analyses = (
        db.query(models.SampleAnalysis)
        .filter(models.SampleAnalysis.probe_id == probe_id)
        .order_by(models.SampleAnalysis.id.asc())
        .all()
    )
    result = db.query(models.ProbeResult).filter(models.ProbeResult.probe_id == probe_id).first()
    if not analyses or not result:
        raise ValueError("No analysis data found for probe")

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    probe_slug = _safe_probe_name(probe.name)
    target_dir = output_root / "reports" / f"{probe_slug}_{ts}"
    target_dir.mkdir(parents=True, exist_ok=True)

    report_manager = ReportManager(target_dir)
    groups_results = {
        probe.name: [(int(row.total_spores), float(row.titer)) for row in analyses]
    }
    generated = report_manager.generate_all_reports(groups_results)
    excel_path = Path(generated["excel"])
    group_report = generated["group_reports"].get(probe.name)
    md_path = Path(group_report) if group_report else target_dir / "analysis_summary.md"
    if not group_report:
        md_path.write_text(
            f"# Probe report: {probe.name}\n\n"
            f"- Method: {result.method}\n"
            f"- Mean titer: {result.mean_titer:.6f}\n"
            f"- Std titer: {result.std_titer:.6f}\n"
            f"- P-value: {result.p_value if result.p_value is not None else 'N/A'}\n",
            encoding="utf-8",
        )

    zip_path = target_dir / "analysis_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(md_path, arcname=md_path.name)
        zf.write(excel_path, arcname=excel_path.name)
    return zip_path
