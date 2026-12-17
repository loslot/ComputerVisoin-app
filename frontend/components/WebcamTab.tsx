"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { wsUrl, type Detection } from "@/lib/api";
import { drawDetections } from "@/lib/draw";
import DetectionList from "./DetectionList";

interface Props {
  conf: number;
  iou: number;
  disabled: boolean;
}

interface WsMessage {
  error?: string;
  skipped?: boolean;
  width: number;
  height: number;
  inference_ms: number;
  detections: Detection[];
}

const SEND_WIDTH = 640; // frames are downscaled to this width before upload
const LIST_REFRESH_MS = 200;

function describeCameraError(err: unknown): string {
  const name = (err as Error)?.name;
  if (name === "NotAllowedError") return "Camera permission was denied. Allow camera access in your browser and try again.";
  if (name === "NotFoundError") return "No camera was found on this device.";
  if (name === "NotReadableError") return "The camera is in use by another application.";
  return (err as Error)?.message || "Could not start the camera.";
}

export default function WebcamTab({ conf, iou, disabled }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const captureRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runningRef = useRef(false);
  const lastTickRef = useRef(0);
  const lastListRef = useRef(0);
  const fpsRef = useRef(0);
  const settingsRef = useRef({ conf, iou });

  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [stats, setStats] = useState({ fps: 0, ms: 0 });
  const [aspect, setAspect] = useState("16 / 9");

  const sendFrame = useCallback(() => {
    const ws = wsRef.current;
    const video = videoRef.current;
    if (!runningRef.current || !ws || ws.readyState !== WebSocket.OPEN || !video || video.videoWidth === 0) return;

    const scale = Math.min(1, SEND_WIDTH / video.videoWidth);
    const w = Math.round(video.videoWidth * scale);
    const h = Math.round(video.videoHeight * scale);
    if (!captureRef.current) captureRef.current = document.createElement("canvas");
    const cap = captureRef.current;
    if (cap.width !== w || cap.height !== h) {
      cap.width = w;
      cap.height = h;
    }
    cap.getContext("2d")?.drawImage(video, 0, 0, w, h);
    cap.toBlob(
      (blob) => {
        if (!blob) {
          requestAnimationFrame(sendFrame);
          return;
        }
        if (runningRef.current && ws.readyState === WebSocket.OPEN) ws.send(blob);
      },
      "image/jpeg",
      0.7,
    );
  }, []);

  const stop = useCallback(() => {
    runningRef.current = false;
    const ws = wsRef.current;
    wsRef.current = null;
    ws?.close();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const overlay = overlayRef.current;
    overlay?.getContext("2d")?.clearRect(0, 0, overlay.width, overlay.height);
    fpsRef.current = 0;
    setRunning(false);
    setStarting(false);
    setDetections([]);
    setStats({ fps: 0, ms: 0 });
  }, []);

  const start = useCallback(async () => {
    if (runningRef.current) return;
    setError(null);
    setStarting(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access needs a secure context. Open the app on http://localhost or over HTTPS.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      const video = videoRef.current;
      if (!video) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();

      const ws = new WebSocket(wsUrl(settingsRef.current.conf, settingsRef.current.iou));
      wsRef.current = ws;
      runningRef.current = true;

      ws.onopen = () => {
        setRunning(true);
        setStarting(false);
        lastTickRef.current = performance.now();
        sendFrame();
      };
      ws.onerror = () => setError("Could not connect to the detection backend.");
      ws.onclose = () => {
        if (runningRef.current) {
          setError((prev) => prev ?? "The connection to the backend closed.");
          stop();
        }
      };
      ws.onmessage = (ev: MessageEvent) => {
        let msg: WsMessage;
        try {
          msg = JSON.parse(ev.data as string) as WsMessage;
        } catch {
          return;
        }
        if (msg.error) {
          setError(msg.error);
          stop();
          return;
        }
        if (msg.skipped) {
          requestAnimationFrame(sendFrame);
          return;
        }

        const overlay = overlayRef.current;
        if (overlay) drawDetections(overlay, msg.detections, msg.width, msg.height);

        const now = performance.now();
        const dt = now - lastTickRef.current;
        lastTickRef.current = now;
        if (dt > 0) fpsRef.current = fpsRef.current ? fpsRef.current * 0.8 + (1000 / dt) * 0.2 : 1000 / dt;

        if (now - lastListRef.current > LIST_REFRESH_MS) {
          lastListRef.current = now;
          setDetections(msg.detections);
          setStats({ fps: Math.round(fpsRef.current * 10) / 10, ms: msg.inference_ms });
        }
        requestAnimationFrame(sendFrame);
      };
    } catch (err) {
      setError(describeCameraError(err));
      stop();
    }
  }, [sendFrame, stop]);

  // Push threshold changes to the live stream without reconnecting.
  useEffect(() => {
    settingsRef.current = { conf, iou };
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ conf, iou }));
  }, [conf, iou]);

  // Release the camera when leaving the tab.
  useEffect(() => stop, [stop]);

  return (
    <div className="workspace">
      <div className="stage-col">
        <div className="stage" style={{ aspectRatio: aspect }}>
          <video
            ref={videoRef}
            className="stage-fill"
            playsInline
            muted
            onLoadedMetadata={(e) => {
              const v = e.currentTarget;
              if (v.videoWidth) setAspect(`${v.videoWidth} / ${v.videoHeight}`);
            }}
          />
          <canvas ref={overlayRef} className="stage-fill overlay" />
          {!running && <div className="stage-empty">{starting ? "Starting…" : "Camera is off"}</div>}
          {running && (
            <div className="stage-badge">
              {stats.fps.toFixed(1)} fps · {stats.ms} ms model
            </div>
          )}
        </div>
        <div className="row">
          {running || starting ? (
            <button className="btn" onClick={stop}>
              Stop camera
            </button>
          ) : (
            <button className="btn primary" disabled={disabled} onClick={() => void start()}>
              Start camera
            </button>
          )}
          <span className="hint">Frames are sent to your backend at up to {SEND_WIDTH}px wide. Nothing is stored.</span>
        </div>
      </div>

      <aside className="side">
        <div className="card">
          <h3>Live detections</h3>
          <DetectionList
            detections={detections}
            emptyText={running ? "Nothing detected in view." : "Start the camera to see live results."}
          />
        </div>
        {error && <p className="error">{error}</p>}
      </aside>
    </div>
  );
}
