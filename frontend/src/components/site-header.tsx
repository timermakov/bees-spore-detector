import { Moon, Sun } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { useTheme } from "next-themes";

import { listProjects } from "@/lib/api";
import { useApp } from "@/context/app-context";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { SidebarTrigger } from "@/components/ui/sidebar";
import { Skeleton } from "@/components/ui/skeleton";

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={() => setTheme(isDark ? "light" : "dark")}
      aria-label="Toggle theme"
    >
      {isDark ? <Sun className="size-4" /> : <Moon className="size-4" />}
    </Button>
  );
}

function ProjectSwitcher() {
  const { projectId, setProjectId } = useApp();
  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects });

  const current = projects.data?.find((p) => p.id === projectId);

  return (
    <Select
      value={projectId === null ? undefined : String(projectId)}
      onValueChange={(value) => setProjectId(Number(value))}
    >
      <SelectTrigger className="w-[220px]" aria-label="Active project">
        <SelectValue placeholder={projects.isLoading ? "Loading…" : "Select project"}>
          {current?.name}
        </SelectValue>
      </SelectTrigger>
      <SelectContent>
        {projects.data?.length ? (
          projects.data.map((project) => (
            <SelectItem key={project.id} value={String(project.id)}>
              {project.name}
            </SelectItem>
          ))
        ) : (
          <div className="px-3 py-2 text-sm text-muted-foreground">No projects yet</div>
        )}
      </SelectContent>
    </Select>
  );
}

export function SiteHeader() {
  return (
    <header className="flex h-14 shrink-0 items-center gap-2 border-b px-4">
      <SidebarTrigger className="-ml-1" />
      <Separator orientation="vertical" className="mr-2 !h-4" />
      <ProjectSwitcher />
      <div className="ml-auto flex items-center gap-1">
        <ThemeToggle />
      </div>
    </header>
  );
}

export function PageSkeleton() {
  return (
    <div className="space-y-4">
      <Skeleton className="h-6 w-48" />
      <Skeleton className="h-32 w-full" />
    </div>
  );
}
