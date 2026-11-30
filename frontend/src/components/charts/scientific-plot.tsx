import { useMemo, useRef } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import { useTheme } from "next-themes";
import { toast } from "sonner";
import type { PlotlyHTMLElement } from "plotly.js";

import PlotlyCore from "@/lib/plotly";

export const Plot = createPlotlyComponent(PlotlyCore);

type Palette = {
  ink: string;
  grid: string;
  accent: string;
  accentMuted: string;
  danger: string;
};

const PALETTES: Record<"light" | "dark", Palette> = {
  light: {
    ink: "#171717",
    grid: "#E5E5E5",
    accent: "#2E6BE6",
    accentMuted: "#9CA3AF",
    danger: "#B42318",
  },
  dark: {
    ink: "#E5E5E5",
    grid: "#2E2E2E",
    accent: "#6C9BF2",
    accentMuted: "#737373",
    danger: "#F87171",
  },
};

export function usePlotlyPalette(): Palette {
  const { resolvedTheme } = useTheme();
  return PALETTES[resolvedTheme === "dark" ? "dark" : "light"];
}

export function scientificLayout(palette: Palette, yLog: boolean) {
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: palette.ink, size: 12, family: "Geist Variable, sans-serif" },
    margin: { t: 28, r: 16, b: 44, l: 60 },
    showlegend: false,
    xaxis: {
      gridcolor: palette.grid,
      zeroline: false,
      showline: true,
      linecolor: palette.grid,
      ticks: "outside" as const,
      tickcolor: palette.grid,
      ticklen: 4,
      automargin: true,
    },
    yaxis: {
      gridcolor: palette.grid,
      zeroline: false,
      type: (yLog ? "log" : "linear") as "log" | "linear",
      tickformat: yLog ? undefined : ".0f",
      automargin: true,
    },
  };
}

export const scientificConfig = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
};

/** Significance stars from a p-value (scientific convention). */
export function significanceStars(p: number | null | undefined): string {
  if (p === null || p === undefined) return "";
  if (p < 0.001) return "***";
  if (p < 0.01) return "**";
  if (p < 0.05) return "*";
  return "n.s.";
}

/** Native Plotly export — replaces the hand-rolled SVG rasterizer. */
export async function downloadPlotlyPng(
  plotRef: React.RefObject<HTMLDivElement | null>,
  filename: string,
): Promise<void> {
  const gd = plotRef.current;
  if (!gd) {
    throw new Error("Nothing to export");
  }
  // Transparent paper renders black in a PNG — swap in a solid theme background.
  const bg =
    getComputedStyle(document.documentElement).getPropertyValue("--background").trim() ||
    "#ffffff";
  await PlotlyCore.relayout(gd as unknown as PlotlyHTMLElement, {
    paper_bgcolor: bg,
    plot_bgcolor: bg,
  });
  const dataUrl = await PlotlyCore.toImage(gd as unknown as PlotlyHTMLElement, {
    format: "png",
    scale: 2,
  });
  await PlotlyCore.relayout(gd as unknown as PlotlyHTMLElement, {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
  });
  const link = document.createElement("a");
  link.href = dataUrl;
  link.download = filename;
  link.click();
}

/** Ref bound to the <Plot> graph div (react-plotly forwards the div ref). */
export function usePlotRef() {
  return useRef<HTMLDivElement | null>(null);
}

export function handleExport(
  plotRef: React.RefObject<HTMLDivElement | null>,
  filename: string,
) {
  downloadPlotlyPng(plotRef, filename)
    .then(() => toast.success("Chart exported"))
    .catch((error: Error) => toast.error(error.message));
}

export const HOVER_TEMPLATE = "Probe: %{x}<br>Titer: %{y:.2f} M spores/ml<extra></extra>";
