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
