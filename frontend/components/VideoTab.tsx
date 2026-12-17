"use client";

import { useEffect, useRef, useState } from "react";
import { detectVideo, type Detection, type VideoResult } from "@/lib/api";
import { drawDetections } from "@/lib/draw";
import DetectionList from "./DetectionList";

interface Props {
  conf: number;
  iou: number;
  disabled: boolean;
}

const STRIDES = [1, 2, 3, 5, 10];

export default function VideoTab({ conf, iou, disabled }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [aspect, setAspect] = useState("16 / 9");
  const [stride, setStride] = useState(3);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState<VideoResult | null>(null);
  const [usedParams, setUsedParams] = useState<{ conf: number; iou: number; stride: number } | null>(null);
  const [current, setCurrent] = useState<Detection[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!file) {
      setUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  useEffect(() => () => abortRef.current?.abort(), []);

  // While the video plays (or is scrubbed), draw the detections of the nearest analysed frame.
  useEffect(() => {
    if (!result) return;
    const frames = result.frames;
    const maxGap = (result.stride / result.fps) * 1.5 + 0.1;
    let raf = 0;
    let lastKey = -2;

    const tick = () => {
      const video = videoRef.current;
      const canvas = overlayRef.current;
      if (video && canvas && frames.length > 0) {
        const t = video.currentTime;
        let lo = 0;
        let hi = frames.length - 1;
        let idx = -1;
        while (lo <= hi) {
          const mid = (lo + hi) >> 1;
          if (frames[mid].t <= t) {
            idx = mid;
            lo = mid + 1;
          } else {
            hi = mid - 1;
          }
        }
        const key = idx >= 0 && t - frames[idx].t <= maxGap ? idx : -1;
        if (key !== lastKey) {
          lastKey = key;
          const dets = key >= 0 ? frames[key].detections : [];
          drawDetections(canvas, dets, result.width, result.height);
          setCurrent(dets);
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [result]);

  const load = (f: File | undefined) => {
    if (!f) return;
    if (!f.type.startsWith("video/")) {
      setError("Please choose a video file (MP4, WebM, MOV…).");
      return;
    }
    abortRef.current?.abort();
    setAnalyzing(false);
    setResult(null);
    setUsedParams(null);
    setCurrent([]);
    setError(null);
    setFile(f);
  };

  const analyze = async () => {
    if (!file) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setAnalyzing(true);
    setError(null);
    try {
      const r = await detectVideo(file, conf, iou, stride, controller.signal);
      setResult(r);
      setUsedParams({ conf, iou, stride });
    } catch (err) {
      if ((err as Error).name !== "AbortError") setError((err as Error).message);
    } finally {
      if (abortRef.current === controller) setAnalyzing(false);
    }
  };

  const outdated = usedParams && (usedParams.conf !== conf || usedParams.iou !== iou);

  return (
    <div className="workspace">
      <div className="stage-col">
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          hidden
          onChange={(e) => {
            load(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        {url ? (
          <>
            <div className="stage" style={{ aspectRatio: aspect }}>
              <video
                ref={videoRef}
                src={url}
                className="stage-fill"
                controls
                playsInline
                muted
                loop
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  if (v.videoWidth) setAspect(`${v.videoWidth} / ${v.videoHeight}`);
                }}
              />
              <canvas ref={overlayRef} className="stage-fill overlay" />
              {analyzing && (
                <div className="stage-busy">
                  <span className="spinner" /> Analyzing video… this can take a while
                </div>
              )}
            </div>
            <div className="row">
              <button className="btn primary" disabled={disabled || analyzing} onClick={() => void analyze()}>
                {result ? "Re-analyze" : "Analyze video"}
              </button>
              <label className="select">
                Every
                <select value={stride} disabled={analyzing} onChange={(e) => setStride(Number(e.target.value))}>
                  {STRIDES.map((s) => (
                    <option key={s} value={s}>
                      {s === 1 ? "frame" : `${s}th frame`}
                    </option>
                  ))}
                </select>
              </label>
              <button className="btn" disabled={analyzing} onClick={() => inputRef.current?.click()}>
                Choose another
              </button>
            </div>
            {outdated && <p className="hint warn">Thresholds changed since the last analysis. Re-analyze to apply them.</p>}
          </>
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
            <strong>Drop a video here</strong>
            <span>or click to browse · MP4, WebM, MOV</span>
          </div>
        )}
      </div>

      <aside className="side">
        <div className="card">
          <h3>Current frame</h3>
          {result && (
            <p className="meta">
              {result.processed_frames} frames analysed (every {result.stride === 1 ? "frame" : `${result.stride}th`}) in{" "}
              {(result.total_ms / 1000).toFixed(1)} s · {result.avg_inference_ms} ms/frame
            </p>
          )}
          <DetectionList
            detections={current}
            emptyText={result ? "Nothing detected in this frame." : "Analyze the video, then press play."}
          />
          {result?.truncated && (
            <p className="hint warn">The video is longer than the server limit, so only the beginning was analysed.</p>
          )}
        </div>
        {error && <p className="error">{error}</p>}
      </aside>
    </div>
  );
}
