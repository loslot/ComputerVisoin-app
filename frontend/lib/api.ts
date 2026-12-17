export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8003").replace(/\/$/, "");

export type Box = [number, number, number, number]; // x1, y1, x2, y2 in source-image pixels

export interface Detection {
  label: string;
  class_id: number;
  confidence: number;
  box: Box;
}

export interface ImageResult {
  width: number;
  height: number;
  inference_ms: number;
  total_ms: number;
  detections: Detection[];
}

export interface VideoFrame {
  t: number;
  detections: Detection[];
}

export interface VideoResult {
  width: number;
  height: number;
  fps: number;
  stride: number;
  processed_frames: number;
  duration: number;
  avg_inference_ms: number;
  total_ms: number;
  truncated: boolean;
  frames: VideoFrame[];
}

export interface Health {
  status: string;
  model_loaded: boolean;
  model_path: string;
  input_size: [number, number] | null;
  model_format: string | null;
  classes: string[];
  providers: string[];
  error: string | null;
}

async function readError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    if (body?.detail) return JSON.stringify(body.detail);
  } catch {
    /* fall through */
  }
  return `Request failed (${res.status} ${res.statusText})`;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new Error(`Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json() as Promise<T>;
}

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return request<Health>(`${API_URL}/health`, { signal, cache: "no-store" });
}

function toForm(file: Blob, fallbackName: string): FormData {
  const form = new FormData();
  form.append("file", file, (file as File).name || fallbackName);
  return form;
}

export function detectImage(file: Blob, conf: number, iou: number, signal?: AbortSignal): Promise<ImageResult> {
  return request<ImageResult>(`${API_URL}/api/detect/image?conf=${conf}&iou=${iou}`, {
    method: "POST",
    body: toForm(file, "image.jpg"),
    signal,
  });
}

export function detectVideo(
  file: File,
  conf: number,
  iou: number,
  stride: number,
  signal?: AbortSignal,
): Promise<VideoResult> {
  return request<VideoResult>(`${API_URL}/api/detect/video?conf=${conf}&iou=${iou}&stride=${stride}`, {
    method: "POST",
    body: toForm(file, "video.mp4"),
    signal,
  });
}

export function wsUrl(conf: number, iou: number): string {
  return `${API_URL.replace(/^http/, "ws")}/ws/detect?conf=${conf}&iou=${iou}`;
}
