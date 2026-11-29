import { useEffect, useMemo, useRef } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  XAxis,
  YAxis,
} from "recharts";
import { Download, FileUp, FlaskConical, Images, FlaskRound } from "lucide-react";
import { toast } from "sonner";

import { downloadChartPng } from "@/lib/chart-export";
import { fmtInt, fmtP, fmtTiter } from "@/lib/format";
import { listImages, listProbes, listProjects, listResults, listSamples, listSpecies } from "@/lib/api";
import type { Probe, ProbeResult } from "@/lib/types";
import { useApp } from "@/context/app-context";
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
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const chartConfig = {
  mean: { label: "Mean titer", color: "var(--chart-1)" },
  control: { label: "Control", color: "var(--chart-2)" },
} satisfies ChartConfig;

type ChartRow = {
  name: string;
  mean: number;
  std: number;
  is_control: boolean;
};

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

export function DashboardPage() {
  const { projectId, setProjectId } = useApp();
  const chartRef = useRef<HTMLDivElement>(null);

  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects });
  const species = useQuery({ queryKey: ["species"], queryFn: listSpecies });
  const probes = useQuery({ queryKey: ["probes"], queryFn: listProbes });
  const samples = useQuery({ queryKey: ["samples"], queryFn: listSamples });
  const images = useQuery({ queryKey: ["images"], queryFn: listImages });
  const results = useQuery({ queryKey: ["probe-results"], queryFn: listResults });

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
  const projectImages = useMemo(
    () => images.data?.filter((img) => probeIds.has(img.sample_id)) ?? [],
    [images.data, probeIds],
  );
  const projectResults = useMemo(
    () => results.data?.filter((r) => probeIds.has(r.probe_id)) ?? [],
    [results.data, probeIds],
  );

  const speciesName = (id: number) =>
    species.data?.find((s) => s.id === id)?.name ?? "—";

  const chartData: ChartRow[] = useMemo(
    () =>
      projectResults
        .map((r: ProbeResult) => {
          const probe = projectProbes.find((p) => p.id === r.probe_id);
          return {
            name: probe?.short_name || probe?.name || `#${r.probe_id}`,
            mean: r.mean_titer,
            std: r.std_titer,
            is_control: probe?.is_control ?? false,
          };
        })
        .sort((a, b) => Number(b.is_control) - Number(a.is_control) || a.name.localeCompare(b.name)),
    [projectResults, projectProbes],
  );

  const controlRows = chartData.filter((row) => row.is_control);
  const treatmentRows = chartData.filter((row) => !row.is_control);
  const meanOf = (rows: ChartRow[]) =>
    rows.length ? rows.reduce((sum, row) => sum + row.mean, 0) / rows.length : null;

  const treatmentMean = meanOf(treatmentRows);
  const controlMean = meanOf(controlRows);
  const recent = [...projectResults].sort((a, b) => b.id - a.id).slice(0, 5);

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
        <Card>
          <CardHeader>
            <CardTitle>Mean titer per probe</CardTitle>
            <CardDescription>
              Error bars show std; gray bars are control probes.
            </CardDescription>
            <CardAction>
              <Button
                variant="outline"
                size="sm"
                onClick={() =>
                  downloadChartPng(chartRef.current, `${project?.name ?? "project"}-titer.png`)
                    .then(() => toast.success("Chart exported"))
                    .catch((error: Error) => toast.error(error.message))
                }
              >
                <Download /> Download PNG
              </Button>
            </CardAction>
          </CardHeader>
          <CardContent>
            {chartData.length === 0 ? (
              <div className="flex h-[300px] items-center justify-center text-sm text-muted-foreground">
                No analyses yet — run Analyze on a probe from the Probes page.
              </div>
            ) : (
            <div ref={chartRef}>
              <ChartContainer config={chartConfig} className="h-[300px] w-full">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: 4, bottom: 4 }}>
                <CartesianGrid vertical={false} strokeDasharray="3 3" />
                <XAxis dataKey="name" tickLine={false} axisLine={false} tickMargin={8} />
                <YAxis
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                  width={48}
                  tickFormatter={(value: number) => fmtTiter(value, 0)}
                />
                <ChartTooltip
                  cursor={false}
                  content={<ChartTooltipContent hideLabel indicator="line" />}
                />
                <Bar dataKey="mean" radius={4} maxBarSize={80} isAnimationActive={false}>
                  {chartData.map((row) => (
                    <Cell key={row.name} fill={row.is_control ? "var(--color-control)" : "var(--color-mean)"} />
                  ))}
                  <ErrorBar dataKey="std" direction="y" width={4} stroke="var(--muted-foreground)" />
                </Bar>
              </BarChart>
              </ChartContainer>
            </div>
            )}
          </CardContent>
        </Card>
      )}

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
                        {probe?.short_name || probe?.name || `#${result.probe_id}`}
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
    </div>
  );
}
