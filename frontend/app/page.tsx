"use client";

import { useCallback, useEffect, useState } from "react";
import { API_URL, getHealth, type Health } from "@/lib/api";
import ImageTab from "@/components/ImageTab";
import VideoTab from "@/components/VideoTab";
import WebcamTab from "@/components/WebcamTab";

type TabId = "image" | "webcam" | "video";

type Status =
  | { kind: "checking" }
  | { kind: "offline"; message: string }
  | { kind: "no-model"; health: Health }
  | { kind: "ready"; health: Health };

const TABS: { id: TabId; label: string }[] = [
  { id: "image", label: "Image" },
  { id: "webcam", label: "Webcam" },
  { id: "video", label: "Video" },
];

const round2 = (v: number) => Math.round(v * 100) / 100;

export default function Home() {
  const [tab, setTab] = useState<TabId>("image");
  const [conf, setConf] = useState(0.25);
  const [iou, setIou] = useState(0.45);
  const [status, setStatus] = useState<Status>({ kind: "checking" });

  const check = useCallback(async () => {
    setStatus({ kind: "checking" });
    try {
      const health = await getHealth();
      setStatus(health.model_loaded ? { kind: "ready", health } : { kind: "no-model", health });
    } catch (err) {
      setStatus({ kind: "offline", message: (err as Error).message });
    }
  }, []);

  useEffect(() => {
    void check();
  }, [check]);

  const blocked = status.kind === "offline" || status.kind === "no-model";

  return (
    <main className="shell">
      <header className="top">
        <div className="brand">
          <h1>Vision Studio</h1>
          <p>Object detection powered by your own ONNX model</p>
        </div>
        <StatusPill status={status} />
      </header>

      {status.kind === "offline" && (
        <div className="banner bad">
          <div>
            <strong>Backend offline.</strong> {status.message}
          </div>
          <button className="btn" onClick={() => void check()}>
            Retry
          </button>
        </div>
      )}
      {status.kind === "no-model" && (
        <div className="banner warn">
          <div>
            <strong>No model loaded.</strong> {status.health.error ?? "Place your .onnx file in backend/models/ and restart the server."}
          </div>
          <button className="btn" onClick={() => void check()}>
            Retry
          </button>
        </div>
      )}

      <div className="toolbar">
        <div className="tabs" role="tablist">
          {TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={tab === t.id}
              className={`tab${tab === t.id ? " active" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div className="sliders">
          <label className="slider">
            <span>
              Confidence <b>{conf.toFixed(2)}</b>
            </span>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(round2(Number(e.target.value)))}
            />
          </label>
          <label className="slider">
            <span>
              IoU (NMS) <b>{iou.toFixed(2)}</b>
            </span>
            <input
              type="range"
              min={0.1}
              max={0.95}
              step={0.05}
              value={iou}
              onChange={(e) => setIou(round2(Number(e.target.value)))}
            />
          </label>
        </div>
      </div>

      {tab === "image" && <ImageTab conf={conf} iou={iou} disabled={blocked} />}
      {tab === "webcam" && <WebcamTab conf={conf} iou={iou} disabled={blocked} />}
      {tab === "video" && <VideoTab conf={conf} iou={iou} disabled={blocked} />}

      <footer className="foot">API: {API_URL}</footer>
    </main>
  );
}

function StatusPill({ status }: { status: Status }) {
  if (status.kind === "checking") return <span className="pill">Connecting…</span>;
  if (status.kind === "offline") return <span className="pill bad">Backend offline</span>;
  if (status.kind === "no-model") return <span className="pill warn">No model</span>;
  const { health } = status;
  const provider = health.providers[0]?.replace("ExecutionProvider", "") ?? "CPU";
  return (
    <span className="pill ok" title={health.model_path}>
      Model ready · {health.classes.length > 0 ? `${health.classes.length} classes · ` : ""}
      {provider}
    </span>
  );
}
