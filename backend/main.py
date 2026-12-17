"""FastAPI server that runs your ONNX object-detection model.

Endpoints
    GET  /health                 model + runtime info
    POST /api/detect/image       multipart image  -> detections
    POST /api/detect/video       multipart video  -> per-frame detections
    WS   /ws/detect              binary JPEG frames in, JSON detections out (webcam)
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from detector import Detector

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else BASE_DIR / path


def _parse_size(value: str) -> Optional[tuple[int, int]]:
    """INPUT_SIZE='640' -> (640, 640);  INPUT_SIZE='480x640' -> (height 480, width 640)."""
    value = value.strip().lower()
    if not value:
        return None
    if "x" in value:
        h, w = value.split("x", 1)
        return int(h), int(w)
    return int(value), int(value)


MODEL_PATH = _resolve(os.getenv("MODEL_PATH", "models/model.onnx"))
LABELS_PATH = _resolve(os.getenv("LABELS_PATH", "labels.txt"))
MODEL_FORMAT = os.getenv("MODEL_FORMAT", "auto").strip().lower()
INPUT_SIZE = _parse_size(os.getenv("INPUT_SIZE", ""))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
MAX_IMAGE_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024)
MAX_VIDEO_BYTES = int(float(os.getenv("MAX_VIDEO_MB", "200")) * 1024 * 1024)
MAX_VIDEO_SECONDS = float(os.getenv("MAX_VIDEO_SECONDS", "60"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = None
    app.state.model_error = None
    if not MODEL_PATH.is_file():
        app.state.model_error = (
            f"Model file not found at {MODEL_PATH}. Copy your .onnx file there or set MODEL_PATH."
        )
        print(f"[warn] {app.state.model_error}")
    else:
        try:
            app.state.detector = Detector(MODEL_PATH, LABELS_PATH, MODEL_FORMAT, INPUT_SIZE)
            info = app.state.detector.describe()
            print(f"[ok] Loaded {MODEL_PATH.name} | input {info['input_size']} | {len(info['classes'])} classes | {info['providers']}")
        except Exception as exc:  # noqa: BLE001 - surface any load failure to the UI
            app.state.model_error = f"Failed to load model: {exc}"
            print(f"[error] {app.state.model_error}")
    yield


app = FastAPI(title="Vision Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------- helpers
def get_detector() -> Detector:
    det: Optional[Detector] = app.state.detector
    if det is None:
        raise HTTPException(status_code=503, detail=app.state.model_error or "Model is not loaded.")
    return det


def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded file as an image.")
    return img


def clamp01(value: float, fallback: float) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return fallback


def process_video(det: Detector, path: str, conf: float, iou: float, stride: int) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open the uploaded file as a video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 30.0
    max_frames = int(MAX_VIDEO_SECONDS * fps)

    frames: list[dict] = []
    width = height = 0
    index = 0
    truncated = False
    started = time.perf_counter()
    inference_total = 0.0
    try:
        while True:
            if index >= max_frames:
                truncated = cap.grab()
                break
            if not cap.grab():
                break
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if not width:
                    height, width = frame.shape[:2]
                result = det.detect(frame, conf, iou)
                inference_total += result["inference_ms"]
                frames.append({"t": round(index / fps, 3), "detections": result["detections"]})
            index += 1
    finally:
        cap.release()

    if not frames:
        raise HTTPException(status_code=400, detail="No frames could be read from the video.")

    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "stride": stride,
        "processed_frames": len(frames),
        "duration": round(index / fps, 3),
        "avg_inference_ms": round(inference_total / len(frames), 1),
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
        "truncated": bool(truncated),
        "frames": frames,
    }


# ------------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    det: Optional[Detector] = app.state.detector
    base = {"status": "ok", "model_loaded": det is not None, "error": app.state.model_error}
    if det is None:
        return {**base, "model_path": str(MODEL_PATH), "input_size": None, "classes": [], "providers": [], "model_format": MODEL_FORMAT}
    return {**base, **det.describe()}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
):
    det = get_detector()
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    img = decode_image(data)
    return await asyncio.to_thread(det.detect, img, conf, iou)


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    stride: int = Query(3, ge=1, le=60, description="Run the model on every Nth frame"),
):
    det = get_detector()
    suffix = Path(file.filename or "").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        size = 0
        with tmp:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail=f"Video is larger than {MAX_VIDEO_BYTES // (1024 * 1024)} MB.")
                tmp.write(chunk)
        return await asyncio.to_thread(process_video, det, tmp.name, conf, iou, stride)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


@app.websocket("/ws/detect")
async def ws_detect(ws: WebSocket, conf: float = 0.25, iou: float = 0.45):
    """Send binary JPEG/PNG frames; receive one JSON result per frame.

    Send a text message like {"conf": 0.4, "iou": 0.5} to change thresholds mid-stream.
    """
    await ws.accept()
    det: Optional[Detector] = app.state.detector
    if det is None:
        await ws.send_json({"error": app.state.model_error or "Model is not loaded."})
        await ws.close(code=1011)
        return

    conf, iou = clamp01(conf, 0.25), clamp01(iou, 0.45)
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            break
        if msg.get("bytes") is not None:
            img = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                await ws.send_json({"skipped": True})
                continue
            result = await asyncio.to_thread(det.detect, img, conf, iou)
            await ws.send_json(result)
        elif msg.get("text") is not None:
            try:
                cfg = json.loads(msg["text"])
                conf = clamp01(cfg.get("conf", conf), conf)
                iou = clamp01(cfg.get("iou", iou), iou)
            except (ValueError, AttributeError):
                pass
