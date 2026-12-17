"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { detectImage, type ImageResult } from "@/lib/api";
import { drawDetections } from "@/lib/draw";
import DetectionList from "./DetectionList";

interface Props {
  conf: number;
  iou: number;
  disabled: boolean;
}

export default function ImageTab({ conf, iou, disabled }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [result, setResult] = useState<ImageResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const run = useCallback(
    async (f: File) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      setLoading(true);
      setError(null);
      try {
        setResult(await detectImage(f, conf, iou, controller.signal));
      } catch (err) {
        if ((err as Error).name !== "AbortError") setError((err as Error).message);
      } finally {
        if (abortRef.current === controller) setLoading(false);
      }
    },
    [conf, iou],
  );

  // Run on a new file, and re-run (debounced) when the sliders move.
  useEffect(() => {
    if (!file || disabled) return;
    const id = setTimeout(() => void run(file), 250);
    return () => clearTimeout(id);
  }, [file, run, disabled]);

  useEffect(() => () => abortRef.current?.abort(), []);

  // Paint the image, then the boxes on top.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !image) return;
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.getContext("2d")?.drawImage(image, 0, 0);
    if (result) drawDetections(canvas, result.detections, canvas.width, canvas.height, false);
  }, [image, result]);

  const load = (f: File | undefined) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Please choose an image file (JPG, PNG, WebP…).");
      return;
    }
    const url = URL.createObjectURL(f);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      setResult(null);
      setError(null);
      setImage(img);
      setFile(f);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setError("That file could not be opened as an image.");
    };
    img.src = url;
  };

  const emptyText = !image
    ? "Upload an image to start."
    : loading
      ? "Running the model…"
      : "Nothing found at this threshold.";

  return (
    <div className="workspace">
      <div className="stage-col">
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            load(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        {image ? (
          <div className="stage">
            <canvas ref={canvasRef} className="stage-canvas" />
            {loading && (
              <div className="stage-busy">
                <span className="spinner" /> Detecting…
              </div>
            )}
          </div>
        ) : (
          <div
            role="button"
            tabIndex={0}
            aria-disabled={disabled}
            className={`dropzone${dragging ? " drag" : ""}${disabled ? " off" : ""}`}
            onClick={() => !disabled && inputRef.current?.click()}
            onKeyDown={(e) => {
              if (!disabled && (e.key === "Enter" || e.key === " ")) {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              if (!disabled) setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              if (!disabled) load(e.dataTransfer.files?.[0]);
            }}
          >
            <strong>Drop an image here</strong>
            <span>or click to browse · JPG, PNG, WebP</span>
          </div>
        )}
      </div>

      <aside className="side">
        <div className="card">
          <h3>Detections</h3>
          {result && (
            <p className="meta">
              {result.detections.length} found · model {result.inference_ms} ms · {result.width}×{result.height}
            </p>
          )}
          <DetectionList detections={result?.detections ?? []} emptyText={emptyText} />
        </div>
        {image && (
          <button className="btn" disabled={disabled} onClick={() => inputRef.current?.click()}>
            Choose another image
          </button>
        )}
        {error && <p className="error">{error}</p>}
      </aside>
    </div>
  );
}
