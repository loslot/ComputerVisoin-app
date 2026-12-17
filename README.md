# Vision Studio

A full-stack computer-vision web app that runs **your own ONNX object-detection model**.

- **Backend:** FastAPI + ONNX Runtime + OpenCV (Python)
- **Frontend:** Next.js (App Router, TypeScript)
- **Inputs:** image upload, live webcam (WebSocket), video file
- **Output:** boxes, labels and confidence drawn over the media, with adjustable confidence / IoU thresholds

```
cv-app/
├── backend/
│   ├── main.py              API: /health, /api/detect/image, /api/detect/video, /ws/detect
│   ├── detector.py          ONNX loading, letterbox preprocessing, decoding, NMS
│   ├── models/              <-- put your model.onnx here
│   ├── labels.example.txt   class names template (optional)
│   ├── .env.example
│   └── tests/               pytest suite using a tiny fake ONNX model
└── frontend/
    ├── app/                 page + layout + styles
    ├── components/          ImageTab, WebcamTab, VideoTab, DetectionList
    └── lib/                 API client + canvas drawing
```

## Quick start

You need Python 3.10+ and Node 18.18+.

**1. Backend**

```bash
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp /path/to/your/best.onnx models/model.onnx          # your trained model
cp .env.example .env                                  # optional
uvicorn main:app --reload --port 8003
```

On start-up it prints the model's input size, class count and execution provider. If the model is missing, the server still starts and the UI shows a clear banner.

**2. Frontend** (second terminal)

```bash
cd frontend
cp .env.local.example .env.local                      # points at http://localhost:8000
npm install
npm run dev                                           # http://localhost:3000
```

## Your model

The detector auto-handles the usual YOLO export layouts:

| Layout | Output shape | Typical models |
|---|---|---|
| `yolov8` | `(1, 4+nc, N)` | YOLOv8, YOLO11 |
| `yolov5` | `(1, N, 5+nc)` | YOLOv5, YOLOv7 |
| `end2end` | `(1, N, 6)` as `x1,y1,x2,y2,score,class` | NMS-free exports (YOLOv10 style) |

It expects a standard image input (RGB, 0–1, letterboxed). NCHW and NHWC inputs, fp16 models and 0–1 normalised box coordinates are handled. Dynamic input sizes need `INPUT_SIZE` (default 640).

**Exporting from Ultralytics:**

```bash
yolo export model=best.pt format=onnx imgsz=640
```

The class names are embedded in that export, so labels work without any extra file. For other frameworks, either list your classes in `backend/labels.txt` (one per line, training order) or leave them out and boxes will read `class_0`, `class_1`, …

### Boxes look wrong or nothing is detected?

1. Check the class order and count in the header pill ("Model ready · N classes").
2. Lower the confidence slider. Under-trained models often score below 0.25.
3. Force the layout in `backend/.env`: `MODEL_FORMAT=yolov8` (or `yolov5` / `end2end`). Auto-detection looks at the output shape, so unusual heads may need a hint.
4. If your model was trained with a different preprocessing (different size, no letterbox, mean/std normalisation), adjust `_preprocess` in `backend/detector.py`. It is about 15 lines.

## Configuration (`backend/.env`)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/model.onnx` | ONNX file (relative to `backend/`) |
| `LABELS_PATH` | `labels.txt` | Optional class names, one per line |
| `MODEL_FORMAT` | `auto` | `auto`, `yolov8`, `yolov5`, `end2end` |
| `INPUT_SIZE` | *(model's)* | `640` or `HEIGHTxWIDTH`, only for dynamic-shape models |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed browser origins |
| `MAX_UPLOAD_MB` | `15` | Image size limit |
| `MAX_VIDEO_MB` | `200` | Video size limit |
| `MAX_VIDEO_SECONDS` | `60` | Only the first N seconds of a video are analysed |

**GPU:** `pip uninstall onnxruntime && pip install onnxruntime-gpu`. CUDA is picked automatically when available (CoreML on macOS builds that include it), with CPU fallback.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Model status, input size, classes, execution providers |
| `POST /api/detect/image?conf=0.25&iou=0.45` | Multipart field `file`. Returns `{width, height, inference_ms, total_ms, detections[]}` |
| `POST /api/detect/video?conf&iou&stride=3` | Multipart field `file`. Runs the model on every `stride`-th frame, returns `{fps, width, height, frames:[{t, detections[]}], …}`. The browser plays the original video and overlays the nearest analysed frame |
| `WS /ws/detect?conf&iou` | Send binary JPEG frames, receive one JSON result per frame. Send text `{"conf":0.4,"iou":0.5}` to change thresholds live |

A detection is `{label, class_id, confidence, box: [x1, y1, x2, y2]}` in **original image pixels**.

```bash
curl -F "file=@photo.jpg" "http://localhost:8000/api/detect/image?conf=0.3"
```

Interactive docs are at http://localhost:8000/docs.

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

The suite builds a tiny fake ONNX model with a known output and checks the whole pipeline: letterbox-to-original coordinate mapping, NMS, thresholds, label lookup, video and WebSocket streaming.

## Notes for production

- **Camera access** needs `http://localhost` or HTTPS. When you deploy behind HTTPS, set `NEXT_PUBLIC_API_URL` to an `https://` URL (the WebSocket then becomes `wss://` automatically) and add your site to `CORS_ORIGINS`.
- CORS does not protect WebSockets. If the API is public, add authentication and check the `Origin` header in `/ws/detect`.
- Video analysis runs inside the request, so long clips tie up a worker. For heavy use, move it to a job queue and poll for results.
- Webcam frames are processed one at a time per connection and are never stored.
# ComputerVisoin-app
