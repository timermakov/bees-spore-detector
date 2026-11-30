import { Skeleton } from "@/components/ui/skeleton";

type Props = {
  title: string;
  description: string;
};

/** Phase placeholder: shell navigation only, content lands in phases 2–5. */
export function PlaceholderPage({ title, description }: Props) {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        <p className="text-sm text-muted-foreground">{description}</p>
      </div>
      <div className="space-y-4">
        <Skeleton className="h-10 w-full" />
        <Skeleton className="h-48 w-full" />
      </div>
    </div>
  );
}
