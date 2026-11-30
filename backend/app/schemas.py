from datetime import datetime

from pydantic import BaseModel


class UserBase(BaseModel):
    email: str
    full_name: str


class UserCreate(UserBase):
    pass


class UserRead(UserBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class SpeciesBase(BaseModel):
    name: str
    latin_name: str | None = None


class SpeciesCreate(SpeciesBase):
    pass


class SpeciesRead(SpeciesBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class ProjectBase(BaseModel):
    user_id: int
    name: str
    description: str | None = None


class ProjectCreate(ProjectBase):
    pass


class ProjectUpdate(BaseModel):
    user_id: int | None = None
    name: str | None = None
    description: str | None = None


class ProjectRead(ProjectBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class ProbeBase(BaseModel):
    project_id: int
    species_id: int
    name: str
    treatment_type: str
    short_name: str | None = None
    is_control: bool = False
    notes: str | None = None


class ProbeCreate(ProbeBase):
    pass


class ProbeUpdate(BaseModel):
    project_id: int | None = None
    species_id: int | None = None
    name: str | None = None
    treatment_type: str | None = None
    short_name: str | None = None
    is_control: bool | None = None
    notes: str | None = None


class ProbeRead(ProbeBase):
    id: int
    label: str
    created_at: datetime

    class Config:
        from_attributes = True


class SampleBase(BaseModel):
    probe_id: int
    replicate_label: str
    collected_at: datetime | None = None


class SampleCreate(SampleBase):
    pass


class SampleUpdate(BaseModel):
    probe_id: int | None = None
    replicate_label: str | None = None
    collected_at: datetime | None = None


class SampleRead(SampleBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class MicroImageRead(BaseModel):
    id: int
    sample_id: int
    filename: str
    file_path: str
    uploaded_at: datetime

    class Config:
        from_attributes = True


class ProbeResultRead(BaseModel):
    id: int
    probe_id: int
    mean_titer: float
    std_titer: float
    n_measurements: int
    p_value: float | None
    method: str
    percentile_rule: str | None = None
    std_titer_before_filter: float | None = None
    std_delta_ratio: float | None = None
    outlier_summary: str | None = None
    updated_at: datetime

    class Config:
        from_attributes = True


class ProbeResultUpsert(BaseModel):
    probe_id: int
    mean_titer: float
    std_titer: float
    n_measurements: int
    p_value: float | None = None
    method: str = "manual"
    percentile_rule: str | None = None
    std_titer_before_filter: float | None = None
    std_delta_ratio: float | None = None
    outlier_summary: str | None = None


class ModelWeightBase(BaseModel):
    project_id: int | None = None
    species_id: int | None = None
    name: str
    group_slug: str | None = None
    path: str
    is_active: bool = False


class ModelWeightCreate(ModelWeightBase):
    pass


class ModelWeightRead(ModelWeightBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class AnalyzeResponse(BaseModel):
    probe_id: int
    mean_titer: float
    std_titer: float
    n_measurements: int
    p_value: float | None
    method: str
    percentile_rule: str | None = None
    std_titer_before_filter: float | None = None
    std_delta_ratio: float | None = None
    outlier_summary: str | None = None


class SpeciesAliasBase(BaseModel):
    species_id: int
    alias: str
    normalized_alias: str
    is_common_abbreviation: bool = False


class SpeciesAliasCreate(BaseModel):
    species_id: int
    alias: str
    is_common_abbreviation: bool = False


class SpeciesAliasRead(SpeciesAliasBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class ImportTypeMappingBase(BaseModel):
    type_name: str
    species_id: int | None = None
    short_name: str | None = None
    suggested_latin_name: str | None = None
    control_probe_name: str | None = None


class ImportTypeMappingRead(ImportTypeMappingBase):
    id: int
    batch_id: int
    created_at: datetime

    class Config:
        from_attributes = True


class ImportBatchRead(BaseModel):
    id: int
    project_id: int
    archive_name: str
    extracted_path: str
    status: str
    created_at: datetime
    type_mappings: list[ImportTypeMappingRead] = []

    class Config:
        from_attributes = True


class ImportArchivePreviewResponse(BaseModel):
    batch: ImportBatchRead
    hierarchy_preview: dict[str, dict[str, list[str]]]
    validation_errors: list[str]


class ImportTypeMappingApply(BaseModel):
    type_name: str
    species_id: int
    short_name: str
    control_probe_name: str | None = None


class ApplyImportRequest(BaseModel):
    mappings: list[ImportTypeMappingApply]


class SampleAnalysisRead(BaseModel):
    id: int
    probe_id: int
    sample_id: int
    titer: float
    n_photos: int
    total_spores: int
    method: str
    metadata_json: str | None = None
    created_at: datetime

    class Config:
        from_attributes = True


class ProbeExclusionRead(BaseModel):
    id: int
    probe_id: int
    sample_id: int
    reason: str
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class AnalyzeRequest(BaseModel):
    mode: str | None = None
    percentile_rule: str | None = None
    excluded_sample_ids: list[int] = []


class ProbeAnalyticsDetailResponse(BaseModel):
    probe_id: int
    analyses: list[SampleAnalysisRead]
    exclusions: list[ProbeExclusionRead]
    iqr_outlier_sample_ids: list[int]


class DownloadReportResponse(BaseModel):
    probe_id: int
    archive_path: str
