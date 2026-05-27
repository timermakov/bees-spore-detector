from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import analytics_service, crud, models, schemas
from app.config import get_settings
from app.db import Base, engine, get_db
from app.import_service import apply_import_mappings, preview_archive_import
from app.report_service import generate_probe_reports
from app.weight_resolver import ensure_weights_catalog_path, resolve_weight_path

settings = get_settings()
app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _not_found(name: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"{name} not found")


def _get_or_404(db: Session, model: type[Any], item_id: int, name: str) -> Any:
    item = crud.get_by_id(db, model, item_id)
    if not item:
        raise _not_found(name)
    return item


upload_dir = Path(settings.upload_dir)
upload_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=upload_dir), name="uploads")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/users", response_model=list[schemas.UserRead])
def list_users(db: Session = Depends(get_db)):
    return crud.list_all(db, models.User)


@app.post("/users", response_model=schemas.UserRead)
def create_user(payload: schemas.UserCreate, db: Session = Depends(get_db)):
    try:
        return crud.create_item(db, models.User, payload.model_dump())
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="User with this email already exists") from exc


@app.get("/species", response_model=list[schemas.SpeciesRead])
def list_species(db: Session = Depends(get_db)):
    return crud.list_all(db, models.Species)


@app.post("/species", response_model=schemas.SpeciesRead)
def create_species(payload: schemas.SpeciesCreate, db: Session = Depends(get_db)):
    return crud.create_item(db, models.Species, payload.model_dump())


@app.put("/species/{species_id}", response_model=schemas.SpeciesRead)
def update_species(species_id: int, payload: schemas.SpeciesCreate, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Species, species_id, "Species")
    return crud.update_item(db, item, payload.model_dump())


@app.delete("/species/{species_id}")
def delete_species(species_id: int, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Species, species_id, "Species")
    crud.delete_item(db, item)
    return {"ok": True}


@app.get("/projects", response_model=list[schemas.ProjectRead])
def list_projects(db: Session = Depends(get_db)):
    return crud.list_all(db, models.Project)


@app.post("/projects", response_model=schemas.ProjectRead)
def create_project(payload: schemas.ProjectCreate, db: Session = Depends(get_db)):
    _get_or_404(db, models.User, payload.user_id, "User")
    return crud.create_item(db, models.Project, payload.model_dump())


@app.put("/projects/{project_id}", response_model=schemas.ProjectRead)
def update_project(project_id: int, payload: schemas.ProjectUpdate, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Project, project_id, "Project")
    data = payload.model_dump(exclude_none=True)
    if "user_id" in data:
        _get_or_404(db, models.User, data["user_id"], "User")
    return crud.update_item(db, item, data)


@app.delete("/projects/{project_id}")
def delete_project(project_id: int, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Project, project_id, "Project")
    crud.delete_item(db, item)
    return {"ok": True}


@app.get("/probes", response_model=list[schemas.ProbeRead])
def list_probes(db: Session = Depends(get_db)):
    return crud.list_all(db, models.Probe)


@app.post("/probes", response_model=schemas.ProbeRead)
def create_probe(payload: schemas.ProbeCreate, db: Session = Depends(get_db)):
    _get_or_404(db, models.Project, payload.project_id, "Project")
    _get_or_404(db, models.Species, payload.species_id, "Species")
    return crud.create_item(db, models.Probe, payload.model_dump())


@app.put("/probes/{probe_id}", response_model=schemas.ProbeRead)
def update_probe(probe_id: int, payload: schemas.ProbeUpdate, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Probe, probe_id, "Probe")
    data = payload.model_dump(exclude_none=True)
    if "project_id" in data:
        _get_or_404(db, models.Project, data["project_id"], "Project")
    if "species_id" in data:
        _get_or_404(db, models.Species, data["species_id"], "Species")
    return crud.update_item(db, item, data)


@app.delete("/probes/{probe_id}")
def delete_probe(probe_id: int, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Probe, probe_id, "Probe")
    crud.delete_item(db, item)
    return {"ok": True}


@app.get("/samples", response_model=list[schemas.SampleRead])
def list_samples(db: Session = Depends(get_db)):
    return crud.list_all(db, models.Sample)


@app.post("/samples", response_model=schemas.SampleRead)
def create_sample(payload: schemas.SampleCreate, db: Session = Depends(get_db)):
    _get_or_404(db, models.Probe, payload.probe_id, "Probe")
    return crud.create_item(db, models.Sample, payload.model_dump())


@app.put("/samples/{sample_id}", response_model=schemas.SampleRead)
def update_sample(sample_id: int, payload: schemas.SampleUpdate, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Sample, sample_id, "Sample")
    data = payload.model_dump(exclude_none=True)
    if "probe_id" in data:
        _get_or_404(db, models.Probe, data["probe_id"], "Probe")
    return crud.update_item(db, item, data)


@app.delete("/samples/{sample_id}")
def delete_sample(sample_id: int, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.Sample, sample_id, "Sample")
    for image in item.images:
        try:
            Path(image.file_path).unlink(missing_ok=True)
        except OSError:
            pass
    crud.delete_item(db, item)
    return {"ok": True}


@app.get("/images", response_model=list[schemas.MicroImageRead])
def list_images(db: Session = Depends(get_db)):
    return crud.list_all(db, models.MicroImage)


@app.post("/samples/{sample_id}/images", response_model=list[schemas.MicroImageRead])
async def upload_images(
    sample_id: int,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    _get_or_404(db, models.Sample, sample_id, "Sample")
    created: list[models.MicroImage] = []
    target_dir = upload_dir / str(sample_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            raise HTTPException(status_code=400, detail="Only JPG/PNG files are supported")
        generated_name = f"{uuid4().hex}_{Path(file.filename).name}"
        target_path = target_dir / generated_name
        with target_path.open("wb") as output:
            output.write(await file.read())
        image = crud.create_item(
            db,
            models.MicroImage,
            {
                "sample_id": sample_id,
                "filename": Path(file.filename).name,
                "file_path": str(target_path.resolve()),
            },
        )
        created.append(image)
    return created


@app.delete("/images/{image_id}")
def delete_image(image_id: int, db: Session = Depends(get_db)):
    image = _get_or_404(db, models.MicroImage, image_id, "Image")
    try:
        Path(image.file_path).unlink(missing_ok=True)
    except OSError:
        pass
    crud.delete_item(db, image)
    return {"ok": True}


@app.get("/probe-results", response_model=list[schemas.ProbeResultRead])
def list_probe_results(db: Session = Depends(get_db)):
    return crud.list_all(db, models.ProbeResult)


@app.post("/probe-results", response_model=schemas.ProbeResultRead)
def upsert_probe_result(payload: schemas.ProbeResultUpsert, db: Session = Depends(get_db)):
    _get_or_404(db, models.Probe, payload.probe_id, "Probe")
    return crud.upsert_probe_result(db=db, **payload.model_dump())


@app.post("/probes/{probe_id}/analyze", response_model=schemas.AnalyzeResponse)
def analyze_probe(
    probe_id: int,
    mode: str | None = None,
    payload: schemas.AnalyzeRequest | None = None,
    db: Session = Depends(get_db),
):
    try:
        payload = payload or schemas.AnalyzeRequest()
        result = analytics_service.analyze_probe(
            db,
            probe_id=probe_id,
            mode=payload.mode or mode,
            percentile_rule=payload.percentile_rule,
            excluded_sample_ids=payload.excluded_sample_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return schemas.AnalyzeResponse(
        probe_id=result.probe_id,
        mean_titer=result.mean_titer,
        std_titer=result.std_titer,
        n_measurements=result.n_measurements,
        p_value=result.p_value,
        method=result.method,
        percentile_rule=result.percentile_rule,
        std_titer_before_filter=result.std_titer_before_filter,
        std_delta_ratio=result.std_delta_ratio,
        outlier_summary=result.outlier_summary,
    )


@app.get("/model-weights", response_model=list[schemas.ModelWeightRead])
def list_model_weights(db: Session = Depends(get_db)):
    return crud.list_all(db, models.ModelWeight)


@app.post("/model-weights", response_model=schemas.ModelWeightRead)
def create_model_weight(payload: schemas.ModelWeightCreate, db: Session = Depends(get_db)):
    if payload.project_id:
        _get_or_404(db, models.Project, payload.project_id, "Project")
    if payload.species_id:
        _get_or_404(db, models.Species, payload.species_id, "Species")
    data = payload.model_dump()
    if not data.get("path"):
        slug = data.get("group_slug") or payload.name
        data["path"] = ensure_weights_catalog_path(slug)
    return crud.create_item(db, models.ModelWeight, data)


@app.delete("/model-weights/{weight_id}")
def delete_model_weight(weight_id: int, db: Session = Depends(get_db)):
    item = _get_or_404(db, models.ModelWeight, weight_id, "ModelWeight")
    crud.delete_item(db, item)
    return {"ok": True}


@app.get("/species-aliases", response_model=list[schemas.SpeciesAliasRead])
def list_species_aliases(db: Session = Depends(get_db)):
    return crud.list_all(db, models.SpeciesAlias)


@app.post("/species-aliases", response_model=schemas.SpeciesAliasRead)
def create_species_alias(payload: schemas.SpeciesAliasCreate, db: Session = Depends(get_db)):
    species = _get_or_404(db, models.Species, payload.species_id, "Species")
    normalized = "".join(ch for ch in payload.alias.lower() if ch.isalnum())
    exists = (
        db.query(models.SpeciesAlias)
        .filter(
            models.SpeciesAlias.species_id == species.id,
            models.SpeciesAlias.normalized_alias == normalized,
        )
        .first()
    )
    if exists:
        return exists
    return crud.create_item(
        db,
        models.SpeciesAlias,
        {
            "species_id": species.id,
            "alias": payload.alias,
            "normalized_alias": normalized,
            "is_common_abbreviation": payload.is_common_abbreviation,
        },
    )


@app.post("/imports/archives", response_model=schemas.ImportArchivePreviewResponse)
async def upload_archive_preview(
    project_id: int,
    archive: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if Path(archive.filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Only ZIP archives are supported")
    raw = await archive.read()
    try:
        batch, preview, errors = preview_archive_import(
            db=db,
            project_id=project_id,
            archive=raw,
            archive_filename=archive.filename,
            uploads_root=upload_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db.refresh(batch)
    return schemas.ImportArchivePreviewResponse(
        batch=batch,
        hierarchy_preview=preview,
        validation_errors=errors,
    )


@app.get("/imports/archives/{batch_id}", response_model=schemas.ImportBatchRead)
def get_import_batch(batch_id: int, db: Session = Depends(get_db)):
    return _get_or_404(db, models.ImportBatch, batch_id, "ImportBatch")


@app.post("/imports/archives/{batch_id}/apply", response_model=schemas.ImportBatchRead)
def apply_import_archive(batch_id: int, payload: schemas.ApplyImportRequest, db: Session = Depends(get_db)):
    batch = _get_or_404(db, models.ImportBatch, batch_id, "ImportBatch")
    try:
        updated = apply_import_mappings(
            db=db,
            batch=batch,
            mappings=[item.model_dump() for item in payload.mappings],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated


@app.get("/probes/{probe_id}/sample-analytics", response_model=schemas.ProbeAnalyticsDetailResponse)
def get_probe_sample_analytics(probe_id: int, db: Session = Depends(get_db)):
    _get_or_404(db, models.Probe, probe_id, "Probe")
    analyses = (
        db.query(models.SampleAnalysis)
        .filter(models.SampleAnalysis.probe_id == probe_id)
        .order_by(models.SampleAnalysis.id.asc())
        .all()
    )
    exclusions = (
        db.query(models.ProbeExclusion)
        .filter(models.ProbeExclusion.probe_id == probe_id, models.ProbeExclusion.is_active.is_(True))
        .order_by(models.ProbeExclusion.id.asc())
        .all()
    )
    iqr_outlier_ids: list[int] = []
    result = db.query(models.ProbeResult).filter(models.ProbeResult.probe_id == probe_id).first()
    if result and result.outlier_summary:
        import json

        try:
            summary = json.loads(result.outlier_summary)
            iqr_outlier_ids = [int(item) for item in summary.get("iqrOutliers", [])]
        except Exception:
            iqr_outlier_ids = []
    return schemas.ProbeAnalyticsDetailResponse(
        probe_id=probe_id,
        analyses=analyses,
        exclusions=exclusions,
        iqr_outlier_sample_ids=iqr_outlier_ids,
    )


@app.get("/probes/{probe_id}/resolved-weight")
def get_resolved_weight(probe_id: int, explicit_path: str | None = None, db: Session = Depends(get_db)):
    probe = _get_or_404(db, models.Probe, probe_id, "Probe")
    path, source = resolve_weight_path(
        db,
        species_id=probe.species_id,
        project_id=probe.project_id,
        explicit_path=explicit_path,
        fallback_path=None,
    )
    return {"probe_id": probe.id, "weight_path": path, "source": source}


@app.get("/probes/{probe_id}/reports/download")
def download_probe_report(probe_id: int, db: Session = Depends(get_db)):
    try:
        zip_path = generate_probe_reports(db=db, probe_id=probe_id, output_root=upload_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(path=str(zip_path), filename=zip_path.name, media_type="application/zip")


def init_db() -> None:
    Base.metadata.create_all(bind=engine)  # pragma: no cover
