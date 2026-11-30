import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { Layout } from "plotly.js";
import { Download, FlaskConical, Play, RefreshCw } from "lucide-react";
import { toast } from "sonner";

import {
  analyzeProbe,
  deleteResource,
  getProbeAnalytics,
  listImages,
  listProbes,
  listProjects,
  listResults,
  listSamples,
  listSpecies,
  reportDownloadUrl,
  type AnalyzePayload,
} from "@/lib/api";
import { fmtInt, fmtP, fmtTiter, P_TONE_CLASS, probeLabel, pValueTone } from "@/lib/format";
import type { Probe, ProbeResult } from "@/lib/types";
import { useApp } from "@/context/app-context";
import {
  Plot,
  handleExport,
  scientificConfig,
  scientificLayout,
  usePlotRef,
  usePlotlyPalette,
} from "@/components/charts/scientific-plot";
import { ConfirmDelete } from "@/components/confirm-delete";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Checkbox } from "@/components/ui/checkbox";

function EmptyState({
  icon: Icon,
  title,
  hint,
  action,
}: {
  icon: typeof FlaskConical;
  title: string;
  hint: string;
  action?: React.ReactNode;
}) {
  return (
    <Card>
      <CardContent className="flex flex-col items-center gap-3 py-14 text-center">
        <Icon className="size-8 text-muted-foreground" />
        <p className="font-medium">{title}</p>
        <p className="max-w-md text-sm text-muted-foreground">{hint}</p>
        {action}
      </CardContent>
    </Card>
  );
}

function AnalyticsPanel({ probeId }: { probeId: number }) {
  const queryClient = useQueryClient();
  const palette = usePlotlyPalette();
  const plotRef = usePlotRef();
  const [percentileRule, setPercentileRule] = useState<string>("none");
  const [manuallyExcluded, setManuallyExcluded] = useState<Set<number>>(new Set());
  const [scatterLog, setScatterLog] = useState(false);

  const analytics = useQuery({
    queryKey: ["sample-analytics", probeId],
    queryFn: () => getProbeAnalytics(probeId),
  });

  // Reset local exclusions when switching probes.
  useEffect(() => {
    setManuallyExcluded(new Set());
    setPercentileRule("none");
  }, [probeId]);

  const analyze = useMutation({
    mutationFn: (payload: AnalyzePayload) => analyzeProbe(probeId, payload),
    onSuccess: () => {
      toast.success("Analysis finished");
      void queryClient.invalidateQueries({ queryKey: ["probe-results"] });
      void queryClient.invalidateQueries({ queryKey: ["sample-analytics", probeId] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  const detail = analytics.data;
  const excludedIds = useMemo(() => {
    const active = new Set(
      (detail?.exclusions ?? []).filter((e) => e.is_active).map((e) => e.sample_id),
    );
    manuallyExcluded.forEach((id) => active.add(id));
    return active;
  }, [detail, manuallyExcluded]);

  const chartData = (detail?.analyses ?? []).map((row) => ({
    sample: `S${row.sample_id}`,
    titer: row.titer,
    excluded: excludedIds.has(row.sample_id),
    iqr: detail?.iqr_outlier_sample_ids.includes(row.sample_id) ?? false,
  }));

  const meanY = useMemo(() => {
    const kept = chartData.filter((point) => !point.excluded);
    const source = kept.length ? kept : chartData;
    if (!source.length) return null;
    return source.reduce((sum, point) => sum + point.titer, 0) / source.length;
  }, [chartData]);

  const toggleExclusion = (sampleId: number) => {
    setManuallyExcluded((prev) => {
      const next = new Set(prev);
      if (next.has(sampleId)) {
        next.delete(sampleId);
      } else {
        next.add(sampleId);
      }
      return next;
    });
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Per-sample analytics</CardTitle>
          <CardDescription>
            Titers of every sample; exclude outliers, then recalculate.
          </CardDescription>
          <CardAction className="flex items-center gap-2">
            <Select value={percentileRule} onValueChange={setPercentileRule}>
              <SelectTrigger className="w-[130px]" aria-label="Percentile rule">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none">No percentile</SelectItem>
                <SelectItem value="p90">Cut p90</SelectItem>
                <SelectItem value="p95">Cut p95</SelectItem>
              </SelectContent>
            </Select>
            <Button
              size="sm"
              onClick={() =>
                analyze.mutate({
                  percentile_rule: percentileRule === "none" ? null : percentileRule,
                  excluded_sample_ids: Array.from(manuallyExcluded),
                })
              }
              disabled={analyze.isPending}
            >
              {analyze.isPending ? <RefreshCw className="animate-spin" /> : <Play />}
              Analyze
            </Button>
          </CardAction>
        </CardHeader>
        <CardContent>
          {analytics.isLoading ? (
            <Skeleton className="h-40 w-full" />
          ) : (detail?.analyses.length ?? 0) === 0 ? (
            <p className="py-6 text-center text-sm text-muted-foreground">
              No per-sample data yet — run the first analysis.
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-10">Excl.</TableHead>
                  <TableHead>Sample</TableHead>
                  <TableHead className="text-right">Titer</TableHead>
                  <TableHead className="text-right">Photos</TableHead>
                  <TableHead className="text-right">Spores</TableHead>
                  <TableHead>Flags</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {detail?.analyses.map((row) => (
                  <TableRow key={row.id}>
                    <TableCell>
                      <Checkbox
                        checked={manuallyExcluded.has(row.sample_id)}
                        onCheckedChange={() => toggleExclusion(row.sample_id)}
                        aria-label={`Exclude sample ${row.sample_id}`}
                      />
                    </TableCell>
                    <TableCell className="font-medium">#{row.sample_id}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fmtTiter(row.titer, 2)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fmtInt(row.n_photos)}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">
                      {fmtInt(row.total_spores)}
                    </TableCell>
                    <TableCell>
                      {detail?.iqr_outlier_sample_ids.includes(row.sample_id) ? (
                        <Badge variant="destructive">IQR</Badge>
                      ) : (
                        <span className="text-muted-foreground">—</span>
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {chartData.length > 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Titer per sample</CardTitle>
            <CardDescription>
              Red points are excluded from the recalculation; dashed line is the probe mean.
            </CardDescription>
            <CardAction className="flex items-center gap-2">
              <Select value={scatterLog ? "log" : "linear"} onValueChange={(v) => setScatterLog(v === "log")}>
                <SelectTrigger className="w-[110px]" aria-label="Y axis scale">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="linear">Linear</SelectItem>
                  <SelectItem value="log">Log₁₀</SelectItem>
                </SelectContent>
              </Select>
              <Button variant="outline" size="sm" onClick={() => handleExport(plotRef, `probe-${probeId}-titers.png`)}>
                <Download /> PNG
              </Button>
            </CardAction>
          </CardHeader>
          <CardContent>
            <Plot
              ref={plotRef}
              data={[
                {
                  type: "scatter",
                  mode: "lines+markers",
                  x: chartData.map((point) => point.sample),
                  y: chartData.map((point) => point.titer),
                  line: { color: palette.accent, width: 2 },
                  marker: {
                    color: chartData.map((point) => (point.excluded ? palette.danger : palette.accent)),
                    size: 9,
                  },
                  hovertemplate: "Sample: %{x}<br>Titer: %{y:.2f} M spores/ml<extra></extra>",
                },
              ]}
              layout={
                {
                  ...scientificLayout(palette, scatterLog),
                  shapes: [
                    {
                      type: "line",
                      xref: "paper",
                      x0: 0,
                      x1: 1,
                      yref: "y",
                      y0: meanY,
                      y1: meanY,
                      line: { color: palette.accentMuted, width: 1.5, dash: "dash" },
                    },
                  ],
                  yaxis: {
                    ...scientificLayout(palette, scatterLog).yaxis,
                    title: { text: "Titer, M spores/ml" },
                  },
                } as Partial<Layout>
              }
              config={scientificConfig}
              className="h-[240px] w-full"
            />
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}

export function ProbesPage() {
  const { projectId } = useApp();
  const queryClient = useQueryClient();
  const [selectedProbeId, setSelectedProbeId] = useState<number | null>(null);

  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects });
  const probes = useQuery({ queryKey: ["probes"], queryFn: listProbes });
  const species = useQuery({ queryKey: ["species"], queryFn: listSpecies });
  const samples = useQuery({ queryKey: ["samples"], queryFn: listSamples });
  const images = useQuery({ queryKey: ["images"], queryFn: listImages });
  const results = useQuery({ queryKey: ["probe-results"], queryFn: listResults });

  const projectProbes = useMemo(
    () => probes.data?.filter((p: Probe) => p.project_id === projectId) ?? [],
    [probes.data, projectId],
  );

  const selectedProbe = projectProbes.find((p) => p.id === selectedProbeId) ?? null;
  const resultByProbe = useMemo(() => {
    const map = new Map<number, ProbeResult>();
    results.data?.forEach((r) => map.set(r.probe_id, r));
    return map;
  }, [results.data]);

  const sampleCount = (probeId: number) =>
    samples.data?.filter((s) => s.probe_id === probeId).length ?? 0;
  const photoCount = (probeId: number) => {
    const ids = new Set(samples.data?.filter((s) => s.probe_id === probeId).map((s) => s.id));
    return images.data?.filter((img) => ids.has(img.sample_id)).length ?? 0;
  };

  if (projects.isLoading || probes.isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-40" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Probes</h1>
        <p className="text-sm text-muted-foreground">
          {projectId === null
            ? "Select a project in the top bar."
            : `${projectProbes.length} probes in ${projects.data?.find((p) => p.id === projectId)?.name ?? "project"}`}
        </p>
      </div>

      {projectId === null || projectProbes.length === 0 ? (
        <EmptyState
          icon={FlaskConical}
          title={projectId === null ? "No project selected" : "No probes in this project"}
          hint="Import a folder archive with microscopy photos, or create probes manually on the Data page."
          action={
            <Button asChild>
              <Link to="/import">
                <Play /> Go to Import
              </Link>
            </Button>
          }
        />
      ) : (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,480px)]">
          <Card>
            <CardContent className="overflow-x-auto pt-6">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Species</TableHead>
                    <TableHead>Probe</TableHead>
                    <TableHead>Alias</TableHead>
                    <TableHead>Type</TableHead>
                    <TableHead className="text-right">Samples</TableHead>
                    <TableHead className="text-right">Photos</TableHead>
                    <TableHead className="text-right">Mean titer</TableHead>
                    <TableHead className="text-right">p-value</TableHead>
                    <TableHead className="text-right">Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {projectProbes.map((probe) => {
                    const result = resultByProbe.get(probe.id);
                    return (
                      <TableRow
                        key={probe.id}
                        className={selectedProbeId === probe.id ? "bg-muted/50" : undefined}
                        onClick={() => setSelectedProbeId(probe.id)}
                      >
                        <TableCell>
                          {species.data?.find((s) => s.id === probe.species_id)?.name ?? "—"}
                        </TableCell>
                        <TableCell className="font-medium">
                          {probeLabel(probe)}
                        </TableCell>
                        <TableCell className="text-muted-foreground">
                          {probe.short_name ?? "—"}
                        </TableCell>
                        <TableCell>
                          {probe.is_control ? (
                            <Badge variant="secondary">control</Badge>
                          ) : (
                            <Badge variant="outline">{probe.treatment_type || "treatment"}</Badge>
                          )}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {fmtInt(sampleCount(probe.id))}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {fmtInt(photoCount(probe.id))}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {result ? fmtTiter(result.mean_titer) : "—"}
                        </TableCell>
                        <TableCell className={`text-right tabular-nums ${result ? P_TONE_CLASS[pValueTone(result.p_value)] : "text-muted-foreground"}`}>
                          {result ? fmtP(result.p_value) : "—"}
                        </TableCell>
                        <TableCell className="text-right">
                          <div
                            className="flex justify-end gap-1"
                            onClick={(event) => event.stopPropagation()}
                          >
                            <Button
                              variant="ghost"
                              size="icon"
                              asChild
                              aria-label="Download report"
                              title="Download report (zip)"
                            >
                              <a href={reportDownloadUrl(probe.id)} target="_blank" rel="noreferrer">
                                <Download className="size-4" />
                              </a>
                            </Button>
                            <ConfirmDelete
                              entityLabel={`probe ${probeLabel(probe)}`}
                              onConfirm={() => {
                                deleteResource(`/probes/${probe.id}`)
                                  .then(() => {
                                    toast.success("Probe deleted");
                                    void queryClient.invalidateQueries({ queryKey: ["probes"] });
                                    void queryClient.invalidateQueries({ queryKey: ["probe-results"] });
                                  })
                                  .catch((error: Error) => toast.error(error.message));
                              }}
                            />
                          </div>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          {selectedProbe ? (
            <AnalyticsPanel probeId={selectedProbe.id} />
          ) : (
            <Card>
              <CardContent className="py-14 text-center text-sm text-muted-foreground">
                Select a probe to see per-sample analytics.
              </CardContent>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
