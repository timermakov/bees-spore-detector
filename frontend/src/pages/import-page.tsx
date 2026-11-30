import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Archive, CheckCircle2, FileUp, TriangleAlert } from "lucide-react";
import { toast } from "sonner";

import {
  importApply,
  importPreview,
  listProjects,
  listSpecies,
  type ImportMappingApply,
} from "@/lib/api";
import type { ImportPreview } from "@/lib/types";
import { useApp } from "@/context/app-context";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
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

type MappingRow = {
  species_id: number | "";
  short_name: string;
  control_probe_name: string;
};

function StepBadge({ step, label, active, done }: { step: number; label: string; active: boolean; done: boolean }) {
  return (
    <div className="flex items-center gap-2">
      <span
        className={`flex size-7 items-center justify-center rounded-full border text-sm ${
          done
            ? "border-primary bg-primary text-primary-foreground"
            : active
              ? "border-primary text-primary"
              : "border-muted-foreground/40 text-muted-foreground"
        }`}
      >
        {done ? <CheckCircle2 className="size-4" /> : step}
      </span>
      <span className={`text-sm ${active || done ? "font-medium" : "text-muted-foreground"}`}>
        {label}
      </span>
    </div>
  );
}

export function ImportPage() {
  const { projectId, setProjectId } = useApp();
  const queryClient = useQueryClient();

  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects });
  const species = useQuery({ queryKey: ["species"], queryFn: listSpecies });

  const [archive, setArchive] = useState<File | null>(null);
  const [preview, setPreview] = useState<ImportPreview | null>(null);
  const [applied, setApplied] = useState<string | null>(null);
  const [mappings, setMappings] = useState<Record<string, MappingRow>>({});

  const previewMutation = useMutation({
    mutationFn: () => {
      if (projectId === null || !archive) throw new Error("Select a project and a ZIP file");
      return importPreview(projectId, archive);
    },
    onSuccess: (data) => {
      setPreview(data);
      setApplied(null);
      const next: Record<string, MappingRow> = {};
      const typeNames = Object.keys(data.hierarchy_preview);
      typeNames.forEach((typeName) => {
        const probeNames = Object.keys(data.hierarchy_preview[typeName]);
        const autoControl =
          probeNames.find((name) => name.toLowerCase().includes("control")) ?? "";
        next[typeName] = { species_id: "", short_name: typeName, control_probe_name: autoControl };
      });
      setMappings(next);
    },
    onError: (error: Error) => toast.error(error.message),
  });

  const applyMutation = useMutation({
    mutationFn: () => {
      if (!preview) throw new Error("No preview to apply");
      const payload: ImportMappingApply[] = Object.entries(mappings).map(([typeName, row]) => {
        if (row.species_id === "") throw new Error(`Map a species for "${typeName}"`);
        return {
          type_name: typeName,
          species_id: row.species_id,
          short_name: row.short_name || typeName,
          control_probe_name: row.control_probe_name || null,
        };
      });
      return importApply(preview.batch.id, payload);
    },
    onSuccess: (batch) => {
      setApplied(`Import applied: batch #${batch.id} (${batch.status})`);
      toast.success("Import applied — probes, samples and images created");
      setPreview(null);
      setArchive(null);
      void queryClient.invalidateQueries({ queryKey: ["probes"] });
      void queryClient.invalidateQueries({ queryKey: ["samples"] });
      void queryClient.invalidateQueries({ queryKey: ["images"] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  const typeNames = useMemo(
    () => (preview ? Object.keys(preview.hierarchy_preview) : []),
    [preview],
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Import archive</h1>
        <p className="text-sm text-muted-foreground">
          Bulk upload: a ZIP with <code>Type/Probe/Sample</code> folders of microscopy photos.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-x-8 gap-y-3">
        <StepBadge step={1} label="Upload ZIP" active={!preview && !applied} done={Boolean(preview) || Boolean(applied)} />
        <StepBadge step={2} label="Map types" active={Boolean(preview)} done={Boolean(applied)} />
        <StepBadge step={3} label="Apply" active={Boolean(applied)} done={Boolean(applied)} />
      </div>

      {applied ? (
        <Alert>
          <CheckCircle2 className="size-4" />
          <AlertTitle>Done</AlertTitle>
          <AlertDescription>
            {applied}. Probes, samples and images are available on the Probes page.
          </AlertDescription>
        </Alert>
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle>1 · Upload ZIP</CardTitle>
          <CardDescription>
            Top-level folders are treated as types (species groups), nested folders as probes and
            replicate samples.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap items-center gap-3">
          <Select
            value={projectId === null ? "" : String(projectId)}
            onValueChange={(value) => setProjectId(Number(value))}
          >
            <SelectTrigger className="w-[240px]" aria-label="Target project">
              <SelectValue placeholder={projects.isLoading ? "Loading…" : "Target project"} />
            </SelectTrigger>
            <SelectContent>
              {projects.data?.map((project) => (
                <SelectItem key={project.id} value={String(project.id)}>
                  {project.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <input
            type="file"
            accept=".zip"
            aria-label="Archive ZIP file"
            className="text-sm text-muted-foreground file:mr-3 file:rounded-md file:border-0 file:bg-primary file:px-3 file:py-1.5 file:text-sm file:text-primary-foreground hover:file:bg-primary/90"
            onChange={(event) => setArchive(event.target.files?.[0] ?? null)}
          />
          <Button
            onClick={() => previewMutation.mutate()}
            disabled={previewMutation.isPending || !archive || projectId === null}
          >
            <FileUp /> Upload + Preview
          </Button>
          {previewMutation.isPending ? <Skeleton className="h-6 w-32" /> : null}
        </CardContent>
      </Card>

      {preview ? (
        <Card>
          <CardHeader>
            <CardTitle>2 · Map types to species</CardTitle>
            <CardDescription>
              {preview.batch.archive_name} — {typeNames.length} type folders recognized.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {preview.validation_errors.length > 0 ? (
              <Alert variant="destructive">
                <TriangleAlert className="size-4" />
                <AlertTitle>Validation warnings</AlertTitle>
                <AlertDescription>{preview.validation_errors.join("; ")}</AlertDescription>
              </Alert>
            ) : null}

            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Type folder</TableHead>
                  <TableHead>Probes / samples found</TableHead>
                  <TableHead>Species</TableHead>
                  <TableHead>Short name</TableHead>
                  <TableHead>Control probe</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {typeNames.map((typeName) => {
                  const probesByType = preview.hierarchy_preview[typeName];
                  const row = mappings[typeName];
                  return (
                    <TableRow key={typeName}>
                      <TableCell className="font-medium">
                        <span className="flex items-center gap-2">
                          <Archive className="size-4 text-muted-foreground" />
                          {typeName}
                        </span>
                      </TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1">
                          {Object.entries(probesByType).map(([probeName, sampleNames]) => (
                            <Badge key={probeName} variant="outline">
                              {probeName} · {sampleNames.length}
                            </Badge>
                          ))}
                        </div>
                      </TableCell>
                      <TableCell>
                        <Select
                          value={row?.species_id === "" ? "" : String(row?.species_id ?? "")}
                          onValueChange={(value) =>
                            setMappings((prev) => ({
                              ...prev,
                              [typeName]: {
                                ...prev[typeName],
                                species_id: Number(value),
                              },
                            }))
                          }
                        >
                          <SelectTrigger className="w-[180px]" aria-label={`Species for ${typeName}`}>
                            <SelectValue placeholder="Select species" />
                          </SelectTrigger>
                          <SelectContent>
                            {species.data?.map((item) => (
                              <SelectItem key={item.id} value={String(item.id)}>
                                {item.name}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </TableCell>
                      <TableCell>
                        <input
                          className="w-[140px] rounded-md border border-input bg-transparent px-2 py-1 text-sm"
                          value={row?.short_name ?? ""}
                          onChange={(event) =>
                            setMappings((prev) => ({
                              ...prev,
                              [typeName]: { ...prev[typeName], short_name: event.target.value },
                            }))
                          }
                          aria-label={`Short name for ${typeName}`}
                        />
                      </TableCell>
                      <TableCell>
                        <Select
                          value={row?.control_probe_name ?? ""}
                          onValueChange={(value) =>
                            setMappings((prev) => ({
                              ...prev,
                              [typeName]: {
                                ...prev[typeName],
                                control_probe_name: value,
                              },
                            }))
                          }
                        >
                          <SelectTrigger className="w-[160px]" aria-label={`Control probe for ${typeName}`}>
                            <SelectValue placeholder="Auto / none" />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="">Auto / none</SelectItem>
                            {Object.keys(probesByType).map((probeName) => (
                              <SelectItem key={probeName} value={probeName}>
                                {probeName}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>

            <Button onClick={() => applyMutation.mutate()} disabled={applyMutation.isPending}>
              {applyMutation.isPending ? "Applying…" : "Apply Import"}
            </Button>
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
