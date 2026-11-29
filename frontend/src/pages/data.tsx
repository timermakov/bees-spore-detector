import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { toast } from "sonner";
import { cn } from "@/lib/utils";

import {
  createProject,
  createSpecies,
  createSpeciesAlias,
  createUser,
  deleteResource,
  listProjects,
  listSpecies,
  listUsers,
} from "@/lib/api";
import { ConfirmDelete } from "@/components/confirm-delete";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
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
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

function DeleteCell({ path, label, invalidate }: { path: string; label: string; invalidate: string[] }) {
  const queryClient = useQueryClient();
  return (
    <ConfirmDelete
      entityLabel={label}
      onConfirm={() => {
        deleteResource(path)
          .then(() => {
            toast.success(`${label} deleted`);
            invalidate.forEach((key) => void queryClient.invalidateQueries({ queryKey: [key] }));
          })
          .catch((error: Error) => toast.error(error.message));
      }}
    />
  );
}

function ProjectsTab() {
  const queryClient = useQueryClient();
  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects });
  const users = useQuery({ queryKey: ["users"], queryFn: listUsers });
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [userId, setUserId] = useState<number | "">("");

  const create = useMutation({
    mutationFn: () => {
      if (userId === "") throw new Error("Select the project owner (create a user first)");
      return createProject({ user_id: userId, name, description: description || null });
    },
    onSuccess: () => {
      toast.success("Project created");
      setOpen(false);
      setName("");
      setDescription("");
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Projects</CardTitle>
        <CardDescription>Every probe, sample and import belongs to a project.</CardDescription>
        <Dialog open={open} onOpenChange={setOpen}>
          <DialogTrigger asChild>
            <button type="button" className={cn(buttonVariants({ size: "sm" }), "w-fit self-start")}>
              <Plus /> New project
            </button>
          </DialogTrigger>
          <DialogContent>
            <DialogHeader>
              <DialogTitle>New project</DialogTitle>
              <DialogDescription>Pick the owner — create users on the Users tab.</DialogDescription>
            </DialogHeader>
            <div className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="project-name">Name</Label>
                <Input id="project-name" value={name} onChange={(e) => setName(e.target.value)} />
              </div>
              <div className="space-y-2">
                <Label htmlFor="project-desc">Description</Label>
                <Input
                  id="project-desc"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                />
              </div>
              <div className="space-y-2">
                <Label>Owner</Label>
                <Select
                  value={userId === "" ? "" : String(userId)}
                  onValueChange={(value) => setUserId(Number(value))}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select user" />
                  </SelectTrigger>
                  <SelectContent>
                    {users.data?.map((user) => (
                      <SelectItem key={user.id} value={String(user.id)}>
                        {user.full_name} ({user.email})
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>
            <DialogFooter>
              <Button onClick={() => create.mutate()} disabled={create.isPending || !name}>
                Create
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </CardHeader>
      <CardContent>
        {projects.isLoading ? (
          <Skeleton className="h-32 w-full" />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Name</TableHead>
                <TableHead>Description</TableHead>
                <TableHead className="w-16" />
              </TableRow>
            </TableHeader>
            <TableBody>
              {projects.data?.map((project) => (
                <TableRow key={project.id}>
                  <TableCell className="font-medium">{project.name}</TableCell>
                  <TableCell className="text-muted-foreground">
                    {project.description ?? "—"}
                  </TableCell>
                  <TableCell>
                    <DeleteCell
                      path={`/projects/${project.id}`}
                      label={`project ${project.name}`}
                      invalidate={["projects"]}
                    />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}

function SpeciesTab() {
  const queryClient = useQueryClient();
  const species = useQuery({ queryKey: ["species"], queryFn: listSpecies });
  const [name, setName] = useState("");
  const [latin, setLatin] = useState("");

  const create = useMutation({
    mutationFn: () => createSpecies({ name, latin_name: latin || null }),
    onSuccess: () => {
      toast.success("Species added");
      setName("");
      setLatin("");
      void queryClient.invalidateQueries({ queryKey: ["species"] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Species</CardTitle>
        <CardDescription>Microsporidia species studied in the platform.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            create.mutate();
          }}
        >
          <div className="space-y-1">
            <Label htmlFor="species-name">Name</Label>
            <Input id="species-name" value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div className="space-y-1">
            <Label htmlFor="species-latin">Latin name</Label>
            <Input id="species-latin" value={latin} onChange={(e) => setLatin(e.target.value)} />
          </div>
          <Button type="submit" disabled={!name || create.isPending}>
            <Plus /> Add
          </Button>
        </form>
        {species.isLoading ? (
          <Skeleton className="h-32 w-full" />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Name</TableHead>
                <TableHead>Latin name</TableHead>
                <TableHead className="w-16" />
              </TableRow>
            </TableHeader>
            <TableBody>
              {species.data?.map((item) => (
                <TableRow key={item.id}>
                  <TableCell className="font-medium">{item.name}</TableCell>
                  <TableCell className="italic text-muted-foreground">
                    {item.latin_name ?? "—"}
                  </TableCell>
                  <TableCell>
                    <DeleteCell
                      path={`/species/${item.id}`}
                      label={`species ${item.name}`}
                      invalidate={["species"]}
                    />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}

function AliasesTab() {
  const queryClient = useQueryClient();
  const species = useQuery({ queryKey: ["species"], queryFn: listSpecies });
  const aliases = useQuery({
    queryKey: ["species-aliases"],
    queryFn: () => import("@/lib/api").then((mod) => mod.api<import("@/lib/types").SpeciesAlias[]>("/species-aliases")),
  });
  const [speciesId, setSpeciesId] = useState<number | "">("");
  const [alias, setAlias] = useState("");
  const [isAbbrev, setIsAbbrev] = useState(false);

  const create = useMutation({
    mutationFn: () => {
      if (speciesId === "") throw new Error("Select a species");
      return createSpeciesAlias({ species_id: speciesId, alias, is_common_abbreviation: isAbbrev });
    },
    onSuccess: () => {
      toast.success("Alias added");
      setAlias("");
      setIsAbbrev(false);
      void queryClient.invalidateQueries({ queryKey: ["species-aliases"] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Species aliases</CardTitle>
        <CardDescription>
          Folder-name synonyms the import wizard matches against (e.g. «VCer» → Nosema ceranae).
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            create.mutate();
          }}
        >
          <div className="space-y-1">
            <Label>Species</Label>
            <Select
              value={speciesId === "" ? "" : String(speciesId)}
              onValueChange={(value) => setSpeciesId(Number(value))}
            >
              <SelectTrigger className="w-[200px]">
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
          </div>
          <div className="space-y-1">
            <Label htmlFor="alias-text">Alias</Label>
            <Input id="alias-text" value={alias} onChange={(e) => setAlias(e.target.value)} />
          </div>
          <div className="flex items-center gap-2 pb-2">
            <Checkbox
              id="alias-abbrev"
              checked={isAbbrev}
              onCheckedChange={(checked) => setIsAbbrev(checked === true)}
            />
            <Label htmlFor="alias-abbrev" className="text-sm font-normal">
              common abbreviation
            </Label>
          </div>
          <Button type="submit" disabled={speciesId === "" || !alias || create.isPending}>
            <Plus /> Add
          </Button>
        </form>
        {aliases.isLoading ? (
          <Skeleton className="h-24 w-full" />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Species</TableHead>
                <TableHead>Alias</TableHead>
                <TableHead>Abbreviation</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {aliases.data?.map((item) => (
                <TableRow key={item.id}>
                  <TableCell>
                    {species.data?.find((s) => s.id === item.species_id)?.name ?? `#${item.species_id}`}
                  </TableCell>
                  <TableCell className="font-medium">{item.alias}</TableCell>
                  <TableCell>{item.is_common_abbreviation ? "yes" : "—"}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}

function UsersTab() {
  const queryClient = useQueryClient();
  const users = useQuery({ queryKey: ["users"], queryFn: listUsers });
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");

  const create = useMutation({
    mutationFn: () => createUser({ email, full_name: fullName }),
    onSuccess: () => {
      toast.success("User added");
      setEmail("");
      setFullName("");
      void queryClient.invalidateQueries({ queryKey: ["users"] });
    },
    onError: (error: Error) => toast.error(error.message),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Users</CardTitle>
        <CardDescription>Platform accounts that own projects.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            create.mutate();
          }}
        >
          <div className="space-y-1">
            <Label htmlFor="user-email">Email</Label>
            <Input id="user-email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} />
          </div>
          <div className="space-y-1">
            <Label htmlFor="user-name">Full name</Label>
            <Input id="user-name" value={fullName} onChange={(e) => setFullName(e.target.value)} />
          </div>
          <Button type="submit" disabled={!email || !fullName || create.isPending}>
            <Plus /> Add
          </Button>
        </form>
        {users.isLoading ? (
          <Skeleton className="h-24 w-full" />
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Email</TableHead>
                <TableHead>Full name</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {users.data?.map((user) => (
                <TableRow key={user.id}>
                  <TableCell className="font-medium">{user.email}</TableCell>
                  <TableCell>{user.full_name}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
}

export function DataPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Data</h1>
        <p className="text-sm text-muted-foreground">Reference tables used across the platform.</p>
      </div>
      <Tabs defaultValue="projects">
        <TabsList>
          <TabsTrigger value="projects">Projects</TabsTrigger>
          <TabsTrigger value="species">Species</TabsTrigger>
          <TabsTrigger value="aliases">Aliases</TabsTrigger>
          <TabsTrigger value="users">Users</TabsTrigger>
        </TabsList>
        <TabsContent value="projects">
          <ProjectsTab />
        </TabsContent>
        <TabsContent value="species">
          <SpeciesTab />
        </TabsContent>
        <TabsContent value="aliases">
          <AliasesTab />
        </TabsContent>
        <TabsContent value="users">
          <UsersTab />
        </TabsContent>
      </Tabs>
    </div>
  );
}
