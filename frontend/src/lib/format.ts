import type { Probe } from "./types";

/**
 * Display label of a probe. The API provides `label` (unique name wins over
 * the type short_name); the fallbacks cover older cached payloads only.
 */
export function probeLabel(probe: Probe | undefined | null): string {
  if (!probe) return "—";
  return probe.label || probe.name?.trim() || probe.short_name || `#${probe.id}`;
}

/** Round for a glance; keep precision for tooltips and exports. */
export function fmtTiter(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

/** Scientific p-value rendering: threshold notation for small values. */
export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || Number.isNaN(p)) return "—";
  if (p < 0.001) return "< 0.001";
  return p.toFixed(3);
}

export type PValueTone = "strong" | "significant" | "marginal" | "ns";

/** Color tone of a p-value: green = significant, amber = suggestive, gray = n.s. */
export function pValueTone(p: number | null | undefined): PValueTone {
  if (p === null || p === undefined || Number.isNaN(p)) return "ns";
  if (p < 0.001) return "strong";
  if (p < 0.05) return "significant";
  if (p < 0.1) return "marginal";
  return "ns";
}

export const P_TONE_CLASS: Record<PValueTone, string> = {
  strong: "font-semibold text-emerald-600 dark:text-emerald-400",
  significant: "font-medium text-emerald-600 dark:text-emerald-400",
  marginal: "text-amber-600 dark:text-amber-400",
  ns: "text-muted-foreground",
};

export function fmtInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return new Intl.NumberFormat("en-US").format(value);
}

export function fmtPercent(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}
