export type User = { id: number; email: string; full_name: string };

export type Species = { id: number; name: string; latin_name?: string | null };

export type SpeciesAlias = {
  id: number;
  species_id: number;
  alias: string;
  is_common_abbreviation: boolean;
};

export type Project = { id: number; user_id: number; name: string; description?: string | null };

export type Probe = {
  id: number;
  label: string;
  project_id: number;
  species_id: number;
  name: string;
  treatment_type: string;
  short_name?: string | null;
  is_control: boolean;
  notes?: string | null;
};

export type Sample = { id: number; probe_id: number; replicate_label: string };

export type ImageRec = { id: number; sample_id: number; filename: string; file_path: string };

export type ProbeResult = {
  id: number;
  probe_id: number;
  mean_titer: number;
  std_titer: number;
  n_measurements: number;
  p_value: number | null;
  method: string;
  percentile_rule?: string | null;
  std_titer_before_filter?: number | null;
  std_delta_ratio?: number | null;
  outlier_summary?: string | null;
};

export type SampleAnalysis = {
  id: number;
  probe_id: number;
  sample_id: number;
  titer: number;
  n_photos: number;
  total_spores: number;
  method: string;
};

export type ProbeExclusion = {
  id: number;
  probe_id: number;
  sample_id: number;
  reason: string;
  is_active: boolean;
};

export type ProbeAnalyticsDetail = {
  probe_id: number;
  analyses: SampleAnalysis[];
  exclusions: ProbeExclusion[];
  iqr_outlier_sample_ids: number[];
};

export type ImportTypeMapping = {
  id: number;
  batch_id: number;
  type_name: string;
  species_id?: number | null;
  short_name?: string | null;
  control_probe_name?: string | null;
};

export type ImportBatch = {
  id: number;
  project_id: number;
  archive_name: string;
  extracted_path: string;
  status: string;
  type_mappings: ImportTypeMapping[];
};

export type ImportPreview = {
  batch: ImportBatch;
  hierarchy_preview: Record<string, Record<string, string[]>>;
  validation_errors: string[];
};
