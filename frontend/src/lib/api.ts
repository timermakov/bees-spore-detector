import type {
  ImageRec,
  Probe,
  ProbeAnalyticsDetail,
  ProbeResult,
  Project,
  Sample,
  Species,
  User,
} from "./types";

export const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }
  return response.json();
}

/** Multipart request for uploads — do not set Content-Type manually. */
export async function apiForm<T>(path: string, form: FormData, method = "POST"): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { method, body: form });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }
  return response.json();
}

export const listUsers = () => api<User[]>("/users");
export const listSpecies = () => api<Species[]>("/species");
export const listProjects = () => api<Project[]>("/projects");
export const listProbes = () => api<Probe[]>("/probes");
export const listSamples = () => api<Sample[]>("/samples");
export const listImages = () => api<ImageRec[]>("/images");
export const listResults = () => api<ProbeResult[]>("/probe-results");
export const getProbeAnalytics = (probeId: number) =>
  api<ProbeAnalyticsDetail>(`/probes/${probeId}/sample-analytics`);

export async function checkHealth(): Promise<boolean> {
  const response = await fetch(`${API_BASE}/health`);
  return response.ok;
}

/* ---------- Mutations ---------- */

export type AnalyzePayload = {
  mode?: string | null;
  percentile_rule?: string | null;
  excluded_sample_ids?: number[];
};

export const analyzeProbe = (probeId: number, payload: AnalyzePayload = {}) =>
  api<ProbeResult>(`/probes/${probeId}/analyze`, {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const createUser = (body: { email: string; full_name: string }) =>
  api<User>("/users", { method: "POST", body: JSON.stringify(body) });

export const createSpecies = (body: { name: string; latin_name?: string | null }) =>
  api<Species>("/species", { method: "POST", body: JSON.stringify(body) });

export const deleteResource = (path: string) => api<void>(path, { method: "DELETE" });

export const createProject = (body: {
  user_id: number;
  name: string;
  description?: string | null;
}) => api<Project>("/projects", { method: "POST", body: JSON.stringify(body) });

export const createProbe = (body: {
  project_id: number;
  species_id: number;
  name: string;
  treatment_type: string;
  short_name?: string | null;
  is_control: boolean;
  notes?: string | null;
}) => api<Probe>("/probes", { method: "POST", body: JSON.stringify(body) });

export const createSample = (body: { probe_id: number; replicate_label: string }) =>
  api<Sample>("/samples", { method: "POST", body: JSON.stringify(body) });

export const uploadImages = (sampleId: number, files: FileList) => {
  const form = new FormData();
  Array.from(files).forEach((file) => form.append("files", file));
  return apiForm<ImageRec[]>(`/samples/${sampleId}/images`, form);
};

export const createSpeciesAlias = (body: {
  species_id: number;
  alias: string;
  is_common_abbreviation?: boolean;
}) =>
  api<import("./types").SpeciesAlias>("/species-aliases", {
    method: "POST",
    body: JSON.stringify(body),
  });

export type ImportMappingApply = {
  type_name: string;
  species_id: number;
  short_name: string;
  control_probe_name?: string | null;
};

export const importPreview = (projectId: number, archive: File) => {
  const form = new FormData();
  form.append("archive", archive);
  return apiForm<import("./types").ImportPreview>(
    `/imports/archives?project_id=${projectId}`,
    form,
  );
};

export const importApply = (batchId: number, mappings: ImportMappingApply[]) =>
  api<import("./types").ImportBatch>(`/imports/archives/${batchId}/apply`, {
    method: "POST",
    body: JSON.stringify({ mappings }),
  });

export function reportDownloadUrl(probeId: number): string {
  return `${API_BASE}/probes/${probeId}/reports/download`;
}
