import { FormEvent, useEffect, useMemo, useState } from "react";
import Plot from "react-plotly.js";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

type User = { id: number; email: string; full_name: string };
type Species = { id: number; name: string; latin_name?: string | null };
type Project = { id: number; user_id: number; name: string; description?: string | null };
type Probe = {
  id: number;
  project_id: number;
  species_id: number;
  name: string;
  treatment_type: string;
  short_name?: string | null;
  is_control: boolean;
  notes?: string | null;
};
type Sample = { id: number; probe_id: number; replicate_label: string };
type ImageRec = { id: number; sample_id: number; filename: string; file_path: string };
type ProbeResult = {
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
type SampleAnalysis = {
  id: number;
  probe_id: number;
  sample_id: number;
  titer: number;
  n_photos: number;
  total_spores: number;
  method: string;
};
type ProbeExclusion = {
  id: number;
  probe_id: number;
  sample_id: number;
  reason: string;
  is_active: boolean;
};
type ProbeAnalyticsDetail = {
  probe_id: number;
  analyses: SampleAnalysis[];
  exclusions: ProbeExclusion[];
  iqr_outlier_sample_ids: number[];
};
type ImportTypeMapping = {
  id: number;
  batch_id: number;
  type_name: string;
  species_id?: number | null;
  short_name?: string | null;
  control_probe_name?: string | null;
};
type ImportBatch = {
  id: number;
  project_id: number;
  archive_name: string;
  extracted_path: string;
  status: string;
  type_mappings: ImportTypeMapping[];
};
type ImportPreview = {
  batch: ImportBatch;
  hierarchy_preview: Record<string, Record<string, string[]>>;
  validation_errors: string[];
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }
  return response.json();
}

export default function App() {
  const [status, setStatus] = useState<string>("");
  const [users, setUsers] = useState<User[]>([]);
  const [species, setSpecies] = useState<Species[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [probes, setProbes] = useState<Probe[]>([]);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [images, setImages] = useState<ImageRec[]>([]);
  const [results, setResults] = useState<ProbeResult[]>([]);
  const [analyticsDetail, setAnalyticsDetail] = useState<ProbeAnalyticsDetail | null>(null);
  const [selectedProbeId, setSelectedProbeId] = useState<number | "">("");
  const [percentileRule, setPercentileRule] = useState<string>("");
  const [manuallyExcluded, setManuallyExcluded] = useState<Set<number>>(new Set());
  const [uploadSampleId, setUploadSampleId] = useState<number | "">("");
  const [uploadFiles, setUploadFiles] = useState<FileList | null>(null);

  const [archiveProjectId, setArchiveProjectId] = useState<number | "">("");
  const [archiveFile, setArchiveFile] = useState<File | null>(null);
  const [archivePreview, setArchivePreview] = useState<ImportPreview | null>(null);
  const [mappingByType, setMappingByType] = useState<
    Record<string, { species_id: number | ""; short_name: string; control_probe_name: string }>
  >({});

  const [newUser, setNewUser] = useState({ email: "", full_name: "" });
  const [newSpecies, setNewSpecies] = useState({ name: "", latin_name: "" });
  const [newProject, setNewProject] = useState({ user_id: "", name: "", description: "" });
  const [newProbe, setNewProbe] = useState({
    project_id: "",
    species_id: "",
    name: "",
    treatment_type: "control",
    short_name: "",
    is_control: false,
    notes: ""
  });
  const [newSample, setNewSample] = useState({ probe_id: "", replicate_label: "1" });

  const refreshAll = async () => {
    setStatus("Loading...");
    try {
      const [u, s, p, pr, sm, im, rs] = await Promise.all([
        api<User[]>("/users"),
        api<Species[]>("/species"),
        api<Project[]>("/projects"),
        api<Probe[]>("/probes"),
        api<Sample[]>("/samples"),
        api<ImageRec[]>("/images"),
        api<ProbeResult[]>("/probe-results")
      ]);
      setUsers(u);
      setSpecies(s);
      setProjects(p);
      setProbes(pr);
      setSamples(sm);
      setImages(im);
      setResults(rs);
      setStatus("");
    } catch (error) {
      setStatus((error as Error).message);
    }
  };

  useEffect(() => {
    void refreshAll();
  }, []);

  const speciesMap = useMemo(() => new Map(species.map((s) => [s.id, s.name])), [species]);
  const probeMap = useMemo(() => new Map(probes.map((p) => [p.id, p])), [probes]);
  const resultMap = useMemo(() => new Map(results.map((r) => [r.probe_id, r])), [results]);

  const submitUser = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api<User>("/users", { method: "POST", body: JSON.stringify(newUser) });
      setNewUser({ email: "", full_name: "" });
      await refreshAll();
    } catch (error) {
      setStatus((error as Error).message);
    }
  };

  const submitSpecies = async (event: FormEvent) => {
    event.preventDefault();
    try {
      await api<Species>("/species", { method: "POST", body: JSON.stringify(newSpecies) });
      setNewSpecies({ name: "", latin_name: "" });
      await refreshAll();
    } catch (error) {
      setStatus((error as Error).message);
    }
  };

  const submitProject = async (event: FormEvent) => {
    event.preventDefault();
    await api<Project>("/projects", {
      method: "POST",
      body: JSON.stringify({ ...newProject, user_id: Number(newProject.user_id) })
    });
    setNewProject({ user_id: "", name: "", description: "" });
    await refreshAll();
  };

  const submitProbe = async (event: FormEvent) => {
    event.preventDefault();
    await api<Probe>("/probes", {
      method: "POST",
      body: JSON.stringify({
        ...newProbe,
        project_id: Number(newProbe.project_id),
        species_id: Number(newProbe.species_id)
      })
    });
    setNewProbe({
      project_id: "",
      species_id: "",
      name: "",
      treatment_type: "control",
      short_name: "",
      is_control: false,
      notes: ""
    });
    await refreshAll();
  };

  const submitSample = async (event: FormEvent) => {
    event.preventDefault();
    await api<Sample>("/samples", {
      method: "POST",
      body: JSON.stringify({ ...newSample, probe_id: Number(newSample.probe_id) })
    });
    setNewSample({ probe_id: "", replicate_label: "1" });
    await refreshAll();
  };

  const uploadImages = async (event: FormEvent) => {
    event.preventDefault();
    if (!uploadSampleId || !uploadFiles || uploadFiles.length === 0) return;
    const data = new FormData();
    Array.from(uploadFiles).forEach((file) => data.append("files", file));
    const response = await fetch(`${API_BASE}/samples/${uploadSampleId}/images`, { method: "POST", body: data });
    if (!response.ok) throw new Error(await response.text());
    setUploadFiles(null);
    await refreshAll();
  };

  const uploadArchivePreview = async (event: FormEvent) => {
    event.preventDefault();
    if (!archiveProjectId) {
      setStatus("Select project before ZIP preview");
      return;
    }
    if (!archiveFile) {
      setStatus("Select ZIP archive before preview");
      return;
    }
    try {
      setStatus("Uploading archive...");
      const data = new FormData();
      data.append("archive", archiveFile);
      const response = await fetch(`${API_BASE}/imports/archives?project_id=${archiveProjectId}`, {
        method: "POST",
        body: data
      });
      if (!response.ok) throw new Error(await response.text());
      const preview = (await response.json()) as ImportPreview;
      setArchivePreview(preview);
      const nextMap: Record<string, { species_id: number | ""; short_name: string; control_probe_name: string }> = {};
      Object.entries(preview.hierarchy_preview).forEach(([typeName, probesByType]) => {
        const probeNames = Object.keys(probesByType);
        const autoControl = probeNames.find((item) => item.toLowerCase().includes("control")) || "";
        nextMap[typeName] = { species_id: "", short_name: typeName, control_probe_name: autoControl };
      });
      setMappingByType(nextMap);
      setStatus(`Preview ready: ${Object.keys(preview.hierarchy_preview).length} type folders`);
    } catch (error) {
      setStatus((error as Error).message);
    }
  };

  const applyArchiveImport = async () => {
    if (!archivePreview) return;
    const mappings = Object.entries(mappingByType).map(([type_name, row]) => ({
      type_name,
      species_id: Number(row.species_id),
      short_name: row.short_name,
      control_probe_name: row.control_probe_name || null
    }));
    await api(`/imports/archives/${archivePreview.batch.id}/apply`, {
      method: "POST",
      body: JSON.stringify({ mappings })
    });
    await refreshAll();
    setStatus("Archive import applied");
  };

  const remove = async (path: string) => {
    await api<{ ok: boolean }>(path, { method: "DELETE" });
    await refreshAll();
  };

  const runAnalysis = async (probeId: number) => {
    await api(`/probes/${probeId}/analyze`, {
      method: "POST",
      body: JSON.stringify({
        mode: "yolo",
        percentile_rule: percentileRule || null,
        excluded_sample_ids: Array.from(manuallyExcluded)
      })
    });
    const details = await api<ProbeAnalyticsDetail>(`/probes/${probeId}/sample-analytics`);
    setAnalyticsDetail(details);
    await refreshAll();
  };

  const loadProbeAnalytics = async (probeId: number) => {
    const details = await api<ProbeAnalyticsDetail>(`/probes/${probeId}/sample-analytics`);
    setAnalyticsDetail(details);
    setManuallyExcluded(new Set(details.exclusions.filter((item) => item.is_active).map((item) => item.sample_id)));
  };

  const downloadReport = (probeId: number) => {
    window.open(`${API_BASE}/probes/${probeId}/reports/download`, "_blank", "noopener,noreferrer");
  };

  const toggleManualExclusion = (sampleId: number) => {
    const next = new Set(manuallyExcluded);
    if (next.has(sampleId)) next.delete(sampleId);
    else next.add(sampleId);
    setManuallyExcluded(next);
  };

  return (
    <div className="container">
      <h1>Bee BioData Platform</h1>
      {status ? <p className="status">{status}</p> : null}

      <section className="card">
        <h2>Archive Import Wizard</h2>
        <form onSubmit={(event) => void uploadArchivePreview(event)}>
          <select
            aria-label="Import project"
            value={archiveProjectId}
            onChange={(e) => setArchiveProjectId(e.target.value ? Number(e.target.value) : "")}
          >
            <option value="">Project</option>
            {projects.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
          <input aria-label="Archive ZIP file" type="file" accept=".zip" onChange={(e) => setArchiveFile(e.target.files?.[0] ?? null)} />
          <button type="submit">Upload ZIP + Preview</button>
        </form>
        {archivePreview ? (
          <>
            {archivePreview.validation_errors.length > 0 ? (
              <p className="status">Validation warnings: {archivePreview.validation_errors.join("; ")}</p>
            ) : null}
            <table>
              <thead>
                <tr>
                  <th>Type Folder</th>
                  <th>Species</th>
                  <th>Short Name</th>
                  <th>Control Probe</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(archivePreview.hierarchy_preview).map(([typeName, probesByType]) => (
                  <tr key={typeName}>
                    <td>{typeName}</td>
                    <td>
                      <select
                        aria-label={`Species mapping for ${typeName}`}
                        value={mappingByType[typeName]?.species_id ?? ""}
                        onChange={(e) =>
                          setMappingByType((prev) => ({
                            ...prev,
                            [typeName]: { ...prev[typeName], species_id: Number(e.target.value) }
                          }))
                        }
                      >
                        <option value="">Select species</option>
                        {species.map((item) => (
                          <option key={item.id} value={item.id}>
                            {item.name}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td>
                      <input
                        aria-label={`Short name for ${typeName}`}
                        value={mappingByType[typeName]?.short_name ?? ""}
                        onChange={(e) =>
                          setMappingByType((prev) => ({
                            ...prev,
                            [typeName]: { ...prev[typeName], short_name: e.target.value }
                          }))
                        }
                      />
                    </td>
                    <td>
                      <select
                        aria-label={`Control probe for ${typeName}`}
                        value={mappingByType[typeName]?.control_probe_name ?? ""}
                        onChange={(e) =>
                          setMappingByType((prev) => ({
                            ...prev,
                            [typeName]: { ...prev[typeName], control_probe_name: e.target.value }
                          }))
                        }
                      >
                        <option value="">Auto/None</option>
                        {Object.keys(probesByType).map((probeName) => (
                          <option key={probeName} value={probeName}>
                            {probeName}
                          </option>
                        ))}
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <button onClick={() => void applyArchiveImport()}>Apply Import</button>
          </>
        ) : null}
      </section>

      <div className="row">
        <section className="card">
          <h2>Users</h2>
          <form onSubmit={submitUser}>
            <input value={newUser.email} onChange={(e) => setNewUser({ ...newUser, email: e.target.value })} placeholder="email" />
            <input value={newUser.full_name} onChange={(e) => setNewUser({ ...newUser, full_name: e.target.value })} placeholder="full name" />
            <button type="submit">Add</button>
          </form>
          <table>
            <thead>
              <tr><th>ID</th><th>Email</th><th>Name</th></tr>
            </thead>
            <tbody>{users.map((u) => <tr key={u.id}><td>{u.id}</td><td>{u.email}</td><td>{u.full_name}</td></tr>)}</tbody>
          </table>
        </section>
        <section className="card">
          <h2>Species</h2>
          <form onSubmit={submitSpecies}>
            <input value={newSpecies.name} onChange={(e) => setNewSpecies({ ...newSpecies, name: e.target.value })} placeholder="species" />
            <input value={newSpecies.latin_name} onChange={(e) => setNewSpecies({ ...newSpecies, latin_name: e.target.value })} placeholder="latin name" />
            <button type="submit">Add</button>
          </form>
          <table>
            <thead>
              <tr><th>ID</th><th>Name</th><th>Latin</th><th /></tr>
            </thead>
            <tbody>{species.map((s) => <tr key={s.id}><td>{s.id}</td><td>{s.name}</td><td>{s.latin_name}</td><td><button className="danger" onClick={() => void remove(`/species/${s.id}`)}>Delete</button></td></tr>)}</tbody>
          </table>
        </section>
      </div>

      <section className="card">
        <h2>Projects</h2>
        <form onSubmit={submitProject}>
          <select aria-label="Project user" value={newProject.user_id} onChange={(e) => setNewProject({ ...newProject, user_id: e.target.value })}>
            <option value="">User</option>
            {users.map((u) => <option key={u.id} value={u.id}>{u.full_name}</option>)}
          </select>
          <input value={newProject.name} onChange={(e) => setNewProject({ ...newProject, name: e.target.value })} placeholder="project name" />
          <input value={newProject.description} onChange={(e) => setNewProject({ ...newProject, description: e.target.value })} placeholder="description" />
          <button type="submit">Add</button>
        </form>
        <table>
          <thead><tr><th>ID</th><th>User</th><th>Name</th><th>Description</th><th /></tr></thead>
          <tbody>{projects.map((p) => <tr key={p.id}><td>{p.id}</td><td>{p.user_id}</td><td>{p.name}</td><td>{p.description}</td><td><button className="danger" onClick={() => void remove(`/projects/${p.id}`)}>Delete</button></td></tr>)}</tbody>
        </table>
      </section>

      <section className="card">
        <h2>Probes</h2>
        <form onSubmit={submitProbe}>
          <select aria-label="Probe project" value={newProbe.project_id} onChange={(e) => setNewProbe({ ...newProbe, project_id: e.target.value })}>
            <option value="">Project</option>
            {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <select aria-label="Probe species" value={newProbe.species_id} onChange={(e) => setNewProbe({ ...newProbe, species_id: e.target.value })}>
            <option value="">Species</option>
            {species.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
          <input value={newProbe.name} onChange={(e) => setNewProbe({ ...newProbe, name: e.target.value })} placeholder="probe name" />
          <input value={newProbe.short_name} onChange={(e) => setNewProbe({ ...newProbe, short_name: e.target.value })} placeholder="short name" />
          <input value={newProbe.treatment_type} onChange={(e) => setNewProbe({ ...newProbe, treatment_type: e.target.value })} placeholder="treatment" />
          <label>
            <input
              type="checkbox"
              checked={newProbe.is_control}
              onChange={(e) => setNewProbe({ ...newProbe, is_control: e.target.checked })}
            />
            Control
          </label>
          <button type="submit">Add</button>
        </form>
        <table>
          <thead><tr><th>ID</th><th>Probe</th><th>Type</th><th>Species</th><th>Ctrl</th><th>Actions</th></tr></thead>
          <tbody>
            {probes.map((p) => (
              <tr key={p.id}>
                <td>{p.id}</td>
                <td>{p.name}</td>
                <td>{p.treatment_type}</td>
                <td>{speciesMap.get(p.species_id) ?? p.species_id}</td>
                <td>{p.is_control ? "yes" : "no"}</td>
                <td>
                  <button onClick={() => { setSelectedProbeId(p.id); void loadProbeAnalytics(p.id); }}>Details</button>{" "}
                  <button onClick={() => void runAnalysis(p.id)}>Analyze</button>{" "}
                  <button onClick={() => downloadReport(p.id)}>Download report</button>{" "}
                  <button className="danger" onClick={() => void remove(`/probes/${p.id}`)}>Delete</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="card">
        <h2>Samples</h2>
        <form onSubmit={submitSample}>
          <select aria-label="Sample probe" value={newSample.probe_id} onChange={(e) => setNewSample({ ...newSample, probe_id: e.target.value })}>
            <option value="">Probe</option>
            {probes.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <input value={newSample.replicate_label} onChange={(e) => setNewSample({ ...newSample, replicate_label: e.target.value })} placeholder="replicate" />
          <button type="submit">Add</button>
        </form>
        <table>
          <thead><tr><th>ID</th><th>Probe</th><th>Replicate</th><th /></tr></thead>
          <tbody>{samples.map((s) => <tr key={s.id}><td>{s.id}</td><td>{probeMap.get(s.probe_id)?.name ?? s.probe_id}</td><td>{s.replicate_label}</td><td><button className="danger" onClick={() => void remove(`/samples/${s.id}`)}>Delete</button></td></tr>)}</tbody>
        </table>
      </section>

      <section className="card">
        <h2>Image Upload</h2>
        <form onSubmit={(e) => void uploadImages(e)}>
          <select aria-label="Upload sample" value={uploadSampleId} onChange={(e) => setUploadSampleId(Number(e.target.value))}>
            <option value="">Sample</option>
            {samples.map((s) => <option key={s.id} value={s.id}>{`${s.id}: ${probeMap.get(s.probe_id)?.name ?? "probe"} / ${s.replicate_label}`}</option>)}
          </select>
          <input aria-label="Sample image files" type="file" multiple onChange={(e) => setUploadFiles(e.target.files)} />
          <button type="submit">Upload JPG/PNG</button>
        </form>
        <table>
          <thead><tr><th>ID</th><th>Sample</th><th>File</th><th /></tr></thead>
          <tbody>{images.map((img) => <tr key={img.id}><td>{img.id}</td><td>{img.sample_id}</td><td>{img.filename}</td><td><button className="danger" onClick={() => void remove(`/images/${img.id}`)}>Delete</button></td></tr>)}</tbody>
        </table>
      </section>

      <section className="card">
        <h2>Per-sample Analytics</h2>
        <form onSubmit={(event) => { event.preventDefault(); if (selectedProbeId) void runAnalysis(Number(selectedProbeId)); }}>
          <select aria-label="Analytics probe" value={selectedProbeId} onChange={(e) => setSelectedProbeId(Number(e.target.value))}>
            <option value="">Probe</option>
            {probes.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <select aria-label="Percentile rule" value={percentileRule} onChange={(e) => setPercentileRule(e.target.value)}>
            <option value="">No percentile cut</option>
            <option value="p90">p90</option>
            <option value="p95">p95</option>
          </select>
          <button type="submit">Recalculate with exclusions</button>
        </form>
        {analyticsDetail ? (
          <>
            <table>
              <thead>
                <tr><th>Exclude</th><th>Sample</th><th>Titer</th><th>Photos</th><th>Spores</th><th>IQR outlier</th></tr>
              </thead>
              <tbody>
                {analyticsDetail.analyses.map((item) => (
                  <tr key={item.id}>
                    <td>
                      <input
                        aria-label={`Exclude sample ${item.sample_id}`}
                        type="checkbox"
                        checked={manuallyExcluded.has(item.sample_id)}
                        onChange={() => toggleManualExclusion(item.sample_id)}
                      />
                    </td>
                    <td>{item.sample_id}</td>
                    <td>{item.titer.toFixed(4)}</td>
                    <td>{item.n_photos}</td>
                    <td>{item.total_spores}</td>
                    <td>{analyticsDetail.iqr_outlier_sample_ids.includes(item.sample_id) ? "yes" : "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Plot
              data={[
                {
                  type: "scatter",
                  mode: "lines+markers",
                  x: analyticsDetail.analyses.map((item) => item.sample_id),
                  y: analyticsDetail.analyses.map((item) => item.titer),
                  marker: {
                    color: analyticsDetail.analyses.map((item) =>
                      manuallyExcluded.has(item.sample_id) ? "#b42318" : "#0b5fff"
                    )
                  }
                }
              ]}
              layout={{ width: 1000, height: 300, title: { text: "Sample titers inside probe" } }}
            />
          </>
        ) : null}
      </section>

      <section className="card">
        <h2>Results Dashboard</h2>
        <table>
          <thead><tr><th>Species</th><th>Probe</th><th>Mean</th><th>Std</th><th>Std before</th><th>Std delta</th><th>n</th><th>P-value</th><th>Method</th></tr></thead>
          <tbody>
            {results.map((r) => {
              const probe = probeMap.get(r.probe_id);
              return (
                <tr key={r.id}>
                  <td>{speciesMap.get(probe?.species_id || 0) ?? "-"}</td>
                  <td>{probe?.name ?? r.probe_id}</td>
                  <td>{r.mean_titer.toFixed(3)}</td>
                  <td>{r.std_titer.toFixed(3)}</td>
                  <td>{(r.std_titer_before_filter ?? 0).toFixed(3)}</td>
                  <td>{((r.std_delta_ratio ?? 0) * 100).toFixed(1)}%</td>
                  <td>{r.n_measurements}</td>
                  <td>{r.p_value?.toFixed(6) ?? "N/A"}</td>
                  <td>{r.method}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {selectedProbeId && resultMap.get(Number(selectedProbeId))?.std_delta_ratio && (resultMap.get(Number(selectedProbeId))?.std_delta_ratio || 0) >= 0.2 ? (
          <p className="status">Warning: p90/p95 or exclusions changed std by 20%+ for selected probe.</p>
        ) : null}
        <Plot
          data={[
            {
              type: "bar",
              x: results.map((r) => probeMap.get(r.probe_id)?.name ?? String(r.probe_id)),
              y: results.map((r) => r.mean_titer),
              error_y: { type: "data", array: results.map((r) => r.std_titer), visible: true }
            }
          ]}
          layout={{
            width: 1000,
            height: 360,
            title: { text: "Mean titer per probe" },
            xaxis: { title: { text: "Probe" } },
            yaxis: { title: { text: "Mean titer (million spores/ml)" } }
          }}
        />
      </section>
    </div>
  );
}
