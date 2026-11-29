/**
 * Serialize the first <svg> inside a chart container to a PNG download.
 *
 * Recharts paints through CSS custom properties and utility classes, which do
 * not resolve inside a standalone SVG blob. Every element therefore gets its
 * computed fill/stroke/font copied as explicit attributes before serialization.
 */
function inlineComputedStyles(svg: SVGSVGElement): SVGSVGElement {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const source = [svg, ...svg.querySelectorAll("*")];
  const target = [clone, ...clone.querySelectorAll("*")];

  source.forEach((node, index) => {
    const el = target[index];
    if (!(el instanceof SVGElement)) return;
    const style = window.getComputedStyle(node);
    for (const prop of ["fill", "stroke", "font-size", "font-family", "font-weight"]) {
      const value = style.getPropertyValue(prop);
      if (value && value !== "none" && value !== "normal") {
        el.setAttribute(prop, value);
      }
    }
    // Dashes come from CSS classes too (grid lines).
    const dash = style.getPropertyValue("stroke-dasharray");
    if (dash && dash !== "none") {
      el.setAttribute("stroke-dasharray", dash);
    }
  });

  return clone;
}

export async function downloadChartPng(
  container: HTMLElement | null,
  filename: string,
  background = "#ffffff",
): Promise<void> {
  const svg = container?.querySelector("svg");
  if (!svg) {
    throw new Error("Nothing to export");
  }

  const rect = svg.getBoundingClientRect();
  const width = Math.max(rect.width, 10);
  const height = Math.max(rect.height, 10);

  const prepared = inlineComputedStyles(svg);
  prepared.setAttribute("width", String(width));
  prepared.setAttribute("height", String(height));
  prepared.setAttribute("xmlns", "http://www.w3.org/2000/svg");

  const serialized = new XMLSerializer().serializeToString(prepared);
  const blob = new Blob([serialized], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);

  try {
    const image = new Image();
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error("Failed to render chart image"));
      image.src = url;
    });

    const scale = 2;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Canvas unavailable");
    }
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);

    const png = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!png) {
      throw new Error("PNG encoding failed");
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(png);
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
  } finally {
    URL.revokeObjectURL(url);
  }
}
