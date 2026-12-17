import type { Detection } from "./api";

/** Stable, well-spread colour per class id (golden-angle hue steps). */
export function colorFor(classId: number): string {
  return `hsl(${(classId * 137.508) % 360} 80% 58%)`;
}

/**
 * Draws boxes + labels on a canvas whose pixel size equals the source image/frame size.
 * The canvas is then scaled with CSS, so line widths and fonts are scaled with the source size.
 * Pass clear=false when the canvas already holds the image underneath.
 */
export function drawDetections(
  canvas: HTMLCanvasElement,
  detections: Detection[],
  width: number,
  height: number,
  clear = true,
): void {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (clear) ctx.clearRect(0, 0, width, height);

  const scale = Math.max(width, height) / 900;
  const lineWidth = Math.max(2, 3 * scale);
  const fontSize = Math.max(12, 15 * scale);
  ctx.lineWidth = lineWidth;
  ctx.lineJoin = "round";
  ctx.font = `600 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const d of detections) {
    const [x1, y1, x2, y2] = d.box;
    const color = colorFor(d.class_id);
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const text = `${d.label} ${Math.round(d.confidence * 100)}%`;
    const padX = fontSize * 0.4;
    const labelH = fontSize * 1.45;
    const labelW = ctx.measureText(text).width + padX * 2;
    const ly = y1 - labelH >= 0 ? y1 - labelH : y1; // put the tag inside the box if there is no room above
    ctx.fillStyle = color;
    ctx.fillRect(x1 - lineWidth / 2, ly, labelW, labelH);
    ctx.fillStyle = "#0b0d12";
    ctx.fillText(text, x1 - lineWidth / 2 + padX, ly + (labelH - fontSize) / 2);
  }
}
