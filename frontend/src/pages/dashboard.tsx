import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueries } from "@tanstack/react-query";
import { Download, FileUp, FlaskConical, FlaskRound, Images } from "lucide-react";
import type { Data, Layout } from "plotly.js";

import {
  getProbeAnalytics,
  listImages,
  listProbes,
  listProjects,
  listResults,
  listSamples,
  listSpecies,
} from "@/lib/api";
import { fmtInt, fmtP, fmtTiter } from "@/lib/format";
import type { Probe } from "@/lib/types";
import { useApp } from "@/context/app-context";
import {
  HOVER_TEMPLATE,
  Plot,
  handleExport,
  scientificConfig,
  scientificLayout,
  significanceStars,
  usePlotRef,
  usePlotlyPalette,
} from "@/components/charts/scientific-plot";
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

function DashboardSkeleton() {
  return (
    <div className="space-y-6">
      <Skeleton className="h-8 w-56" />
      <div className="grid gap-4 lg:grid-cols-4">
        <Skeleton className="h-36" />
        <Skeleton className="h-36" />
        <Skeleton className="h-36" />
        <Skeleton className="h-36" />
      </div>
      <Skeleton className="h-80 w-full" />
    </div>
  );
}

function EmptyProjectState() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>No project selected</CardTitle>
        <CardDescription>
          Pick a project in the top bar to see titers, or create one on the Data page.
        </CardDescription>
      </CardHeader>
    </Card>
  );
}

function EmptyProbesState({ projectHasData }: { projectHasData: boolean }) {
  if (!projectHasData) return null;
  return (
    <Card>
      <CardContent className="flex flex-col items-center gap-3 py-12 text-center">
        <FlaskConical className="size-8 text-muted-foreground" />
        <p className="text-sm text-muted-foreground">
          No probes in this project yet. Import a folder archive or create a probe manually.
        </p>
        <div className="flex gap-2">
          <Button asChild>
            <Link to="/import">
              <FileUp /> Import archive
            </Link>
          </Button>
          <Button asChild variant="outline">
            <Link to="/probes">New probe</Link>
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

function KpiCard({
  icon: Icon,
  label,
  value,
}: {
  icon: typeof FlaskConical;
  label: string;
  value: string;
}) {
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardDescription className="flex items-center gap-1.5">
          <Icon className="size-3.5" />
          {label}
        </CardDescription>
        <CardTitle className="text-2xl tabular-nums">{value}</CardTitle>
      </CardHeader>
      <CardContent />
    </Card>
  );
}

function LogToggle({ value, onChange }: { value: boolean; onChange: (v: boolean) => void }) {
  return (
    <Select value={value ? "log" : "linear"} onValueChange={(v) => onChange(v === "log")}>
      <SelectTrigger className="w-[110px]" aria-label="Y axis scale">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value="linear">Linear</SelectItem>
        <SelectItem value="log">Log₁₀</SelectItem>
      </SelectContent>
    </Select>
  );
}

export function DashboardPage() {
  const { projectId, setProjectId } = useApp();
  const palette = usePlotlyPalette();
  const barRef = usePlotRef();
  const boxRef = usePlotRef();

  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects });
  const species = useQuery({ queryKey: ["species"], queryFn: listSpecies });
  const probes = useQuery({ queryKey: ["probes"], queryFn: listProbes });
  const samples = useQuery({ queryKey: ["samples"], queryFn: listSamples });
  const images = useQuery({ queryKey: ["images"], queryFn: listImages });
  const results = useQuery({ queryKey: ["probe-results"], queryFn: listResults });

  const [barLog, setBarLog] = useState(false);
  const [boxLog, setBoxLog] = useState(false);

  // Convenience: with a single project, select it automatically.
  useEffect(() => {
    if (projectId === null && projects.data && projects.data.length === 1) {
      setProjectId(projects.data[0].id);
    }
  }, [projectId, projects.data, setProjectId]);

  const project = projects.data?.find((p) => p.id === projectId) ?? null;

  const projectProbes = useMemo(
    () => probes.data?.filter((p: Probe) => p.project_id === projectId) ?? [],
    [probes.data, projectId],
  );
  const probeIds = useMemo(() => new Set(projectProbes.map((p) => p.id)), [projectProbes]);
  const projectSamples = useMemo(
    () => samples.data?.filter((s) => probeIds.has(s.probe_id)) ?? [],
    [samples.data, probeIds],
  );
  const projectSampleIds = useMemo(
    () => new Set(projectSamples.map((s) => s.id)),
    [projectSamples],
  );
  const projectImages = useMemo(
    () => images.data?.filter((img) => projectSampleIds.has(img.sample_id)) ?? [],
    [images.data, projectSampleIds],
  );
  const projectResults = useMemo(
    () => results.data?.filter((r) => probeIds.has(r.probe_id)) ?? [],
    [results.data, probeIds],
  );

  // Per-sample titers of every probe in the project — for the box plot.
  const analyticsQueries = useQueries({
    queries: projectProbes.map((probe) => ({
      queryKey: ["sample-analytics", probe.id],
      queryFn: () => getProbeAnalytics(probe.id),
    })),
  });
  const analyticsLoaded = analyticsQueries.every((q) => !q.isLoading);

  const speciesName = (id: number) => species.data?.find((s) => s.id === id)?.name ?? "—";

  // Probe names are unique within a project; the imported short_name is per-type
  // and repeats across probes of the same species group.
  const probeLabel = (probe: Probe) =>
    probe.name?.trim() || probe.short_name || `#${probe.id}`;

  type ChartRow = {
    name: string;
    label: string;
    mean: number | null;
    std: number | null;
    p: number | null;
    is_control: boolean;
  };

  const chartRows: ChartRow[] = useMemo(
    () =>
      projectProbes.map((probe) => {
        const result = projectResults.find((r) => r.probe_id === probe.id);
        return {
          name: probeLabel(probe),
          label: probeLabel(probe),
          mean: result?.mean_titer ?? null,
          std: result?.std_titer ?? null,
          p: result?.p_value ?? null,
          is_control: probe.is_control,
        };
      }),
    [projectProbes, projectResults],
  );

  const treatmentRows = chartRows.filter((row) => !row.is_control && row.mean !== null);
  const controlRows = chartRows.filter((row) => row.is_control && row.mean !== null);
  const meanOf = (rows: ChartRow[]) =>
    rows.length ? rows.reduce((sum, row) => sum + (row.mean ?? 0), 0) / rows.length : null;

  const treatmentMean = meanOf(treatmentRows);
  const controlMean = meanOf(controlRows);
  const recent = [...projectResults].sort((a, b) => b.id - a.id).slice(0, 5);

  // Bar traces: split control vs treatment so legend colors carry meaning.
  const barTraces: Data[] = [
    {
      type: "bar",
      name: "Treatment",
      x: treatmentRows.map((row) => row.name),
      y: treatmentRows.map((row) => row.mean),
      error_y: {
        type: "data",
        array: treatmentRows.map((row) => row.std),
        visible: true,
        color: palette.ink,
        thickness: 1.5,
        width: 5,
      },
      marker: { color: palette.accent },
      hovertemplate: HOVER_TEMPLATE + "<extra>Treatment</extra>",
    },
    {
      type: "bar",
      name: "Control",
      x: controlRows.map((row) => row.name),
      y: controlRows.map((row) => row.mean),
      error_y: {
        type: "data",
        array: controlRows.map((row) => row.std),
        visible: true,
        color: palette.ink,
        thickness: 1.5,
        width: 5,
      },
      marker: { color: palette.accentMuted },
      hovertemplate: HOVER_TEMPLATE + "<extra>Control</extra>",
    },
  ];

  // Significance stars of each treatment probe against the control group.
  const starAnnotations: Partial<Layout["annotations"]> = treatmentRows
    .filter((row) => (row.p ?? 1) !== null)
    .map((row) => ({
      x: row.name,
      y: (row.mean ?? 0) + (row.std ?? 0),
      text: significanceStars(row.p),
      showarrow: false,
      yanchor: "bottom",
      font: { size: 13, color: palette.ink },
    }));

  // Box plot rows: every analyzed sample in the project, excluded points red.
  const boxRows = useMemo(() => {
    const rows: { label: string; titer: number; excluded: boolean }[] = [];
    analyticsQueries.forEach((query, index) => {
      const probe = projectProbes[index];
      if (!query.data || !probe) return;
      const excluded = new Set(
        query.data.exclusions.filter((e) => e.is_active).map((e) => e.sample_id),
      );
      query.data.analyses.forEach((row) => {
        rows.push({
          label: probeLabel(probe),
          titer: row.titer,
          excluded: excluded.has(row.sample_id),
        });
      });
    });
    return rows;
  }, [analyticsQueries, projectProbes]);

  const boxTraces: Data[] = [
    {
      type: "box",
      x: boxRows.map((row) => row.label),
      y: boxRows.map((row) => row.titer),
      boxpoints: "all",
      pointpos: 0,
      jitter: 0.25,
      whiskerwidth: 0.5,
      marker: {
        color: boxRows.map((row) => (row.excluded ? palette.danger : palette.accent)),
        size: 6,
      },
      line: { color: palette.accent },
      fillcolor: "rgba(46,107,230,0.12)",
      hovertemplate: HOVER_TEMPLATE + "<extra></extra>",
    },
  ];

  const hasAnalyses = projectResults.length > 0;

  if (projects.isLoading || probes.isLoading) return <DashboardSkeleton />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Dashboard</h1>
        <p className="text-sm text-muted-foreground">
          {project ? project.name : "Overview of the selected project"}
          {project?.description ? ` — ${project.description}` : ""}
        </p>
      </div>

      {projectId === null ? <EmptyProjectState /> : null}

      <div className="grid gap-4 lg:grid-cols-4">
        <Card className="lg:col-span-1">
          <CardHeader className="pb-2">
            <CardDescription>Mean titer, treatment probes</CardDescription>
            <CardTitle className="text-4xl tabular-nums">
              {fmtTiter(treatmentMean, 1)}
              <span className="ml-1 text-sm font-normal text-muted-foreground">M spores/ml</span>
            </CardTitle>
            <CardDescription>
              {controlMean !== null
                ? `Control probes: ${fmtTiter(controlMean, 1)} M spores/ml`
                : "No control probe analyzed"}
            </CardDescription>
          </CardHeader>
          <CardContent />
        </Card>
        <KpiCard icon={FlaskConical} label="Probes" value={fmtInt(projectProbes.length)} />
        <KpiCard icon={FlaskRound} label="Samples" value={fmtInt(projectSamples.length)} />
        <KpiCard icon={Images} label="Photos" value={fmtInt(projectImages.length)} />
      </div>

      {projectProbes.length === 0 ? (
        <EmptyProbesState projectHasData={projectId !== null} />
      ) : (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Mean titer per probe</CardTitle>
              <CardDescription>
                Error bars show SD. Stars mark significance of the probe against the control group
                (* p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001, n.s. — not significant).
              </CardDescription>
              <CardAction className="flex items-center gap-2">
                <LogToggle value={barLog} onChange={setBarLog} />
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    handleExport(barRef, `${project?.name ?? "project"}-titer.png`)
                  }
                >
                  <Download /> Download PNG
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent>
              {hasAnalyses ? (
                <Plot
                  ref={barRef}
                  data={barTraces}
                  layout={
                    {
                      ...scientificLayout(palette, barLog),
                      barmode: "group",
                      bargap: 0.35,
                      annotations: starAnnotations,
                      showlegend: chartRows.some((row) => row.is_control),
                      legend: { orientation: "h", y: 1.12 },
                      yaxis: {
                        ...scientificLayout(palette, barLog).yaxis,
                        title: { text: "Titer, M spores/ml" },
                      },
                    } as Partial<Layout>
                  }
                  config={scientificConfig}
                  className="h-[340px] w-full"
                />
              ) : (
                <div className="flex h-[340px] items-center justify-center text-sm text-muted-foreground">
                  No analyses yet — run Analyze on a probe from the Probes page.
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Titer distribution across probes</CardTitle>
              <CardDescription>
                Box plots over analyzed samples: median, quartiles and every replicate as a point.
                Red points are excluded from the recalculation.
              </CardDescription>
              <CardAction className="flex items-center gap-2">
                <LogToggle value={boxLog} onChange={setBoxLog} />
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => handleExport(boxRef, `${project?.name ?? "project"}-distribution.png`)}
                >
                  <Download /> Download PNG
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent>
              {analyticsLoaded && boxRows.length > 0 ? (
                <Plot
                  ref={boxRef}
                  data={boxTraces}
                  layout={
                    {
                      ...scientificLayout(palette, boxLog),
                      boxmode: "group",
                      yaxis: {
                        ...scientificLayout(palette, boxLog).yaxis,
                        title: { text: "Titer, M spores/ml" },
                      },
                    } as Partial<Layout>
                  }
                  config={scientificConfig}
                  className="h-[340px] w-full"
                />
              ) : (
                <div className="flex h-[340px] items-center justify-center text-sm text-muted-foreground">
                  {analyticsLoaded
                    ? "No per-sample data yet — run Analyze on a probe from the Probes page."
                    : "Loading sample analytics…"}
                </div>
              )}
            </CardContent>
          </Card>

          {recent.length > 0 ? (
            <Card>
              <CardHeader>
                <CardTitle>Latest results</CardTitle>
                <CardDescription>Five most recent probe analyses in this project.</CardDescription>
              </CardHeader>
              <CardContent>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Species</TableHead>
                      <TableHead>Probe</TableHead>
                      <TableHead className="text-right">Mean titer</TableHead>
                      <TableHead className="text-right">n</TableHead>
                      <TableHead className="text-right">p-value</TableHead>
                      <TableHead>Method</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {recent.map((result) => {
                      const probe = projectProbes.find((p) => p.id === result.probe_id);
                      return (
                        <TableRow key={result.id}>
                          <TableCell>{probe ? speciesName(probe.species_id) : "—"}</TableCell>
                          <TableCell className="font-medium">
                            {probe ? probeLabel(probe) : `#${result.probe_id}`}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {fmtTiter(result.mean_titer)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {fmtInt(result.n_measurements)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {fmtP(result.p_value)}
                          </TableCell>
                          <TableCell>
                            <Badge variant="outline">{result.method}</Badge>
                          </TableCell>
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              </CardContent>
            </Card>
          ) : null}
        </>
      )}
    </div>
  );
}
