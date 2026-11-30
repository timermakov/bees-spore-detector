import type { Probe } from "./types";

/**
 * Display label of a probe. Probe `name` is unique within a project
 * (control, DcH, PTP3+CS…); the imported `short_name` marks the species group
 * and repeats across all probes of that type — so the name wins.
 */
export function probeLabel(probe: Probe | undefined | null): string {
  if (!probe) return "—";
  return probe.name?.trim() || probe.short_name || `#${probe.id}`;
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

export function fmtInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return new Intl.NumberFormat("en-US").format(value);
}

export function fmtPercent(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}
