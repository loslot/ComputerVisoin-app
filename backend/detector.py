"""ONNX object-detection wrapper.

Supports the output layouts produced by the common YOLO families:

* ``yolov8``  - (1, 4 + num_classes, N)  YOLOv8 / YOLO11 style, boxes are cx, cy, w, h
* ``yolov5``  - (1, N, 5 + num_classes)  YOLOv5 / YOLOv7 style, boxes are cx, cy, w, h + objectness
* ``end2end`` - (1, N, 6)                already NMS-ed rows of x1, y1, x2, y2, score, class

The layout is auto-detected from the output shape. Override it with MODEL_FORMAT
if your model is detected wrongly (see README).
"""
from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort

PAD_VALUE = (114, 114, 114)
MAX_CANDIDATES = 3000
MAX_DETECTIONS = 300
VALID_FORMATS = ("auto", "yolov8", "yolov5", "end2end")


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression on xyxy boxes. Returns kept indices."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


class Detector:
    def __init__(
        self,
        model_path: str | Path,
        labels_path: Optional[str | Path] = None,
        model_format: str = "auto",
        input_size: Optional[tuple[int, int]] = None,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        if model_format not in VALID_FORMATS:
            raise ValueError(f"MODEL_FORMAT must be one of {VALID_FORMATS}, got {model_format!r}")

        self.model_path = str(model_path)
        self.model_format = model_format

        options = ort.SessionOptions()
        options.log_severity_level = 3
        available = ort.get_available_providers()
        wanted = list(providers) if providers else [
            "CUDAExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]
        chosen = [p for p in wanted if p in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, sess_options=options, providers=chosen)
        self.providers = self.session.get_providers()

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.fp16 = "float16" in inp.type
        shape = list(inp.shape)
        if len(shape) != 4:
            raise ValueError(f"Expected a 4D image input, got shape {shape}")

        # NCHW is the default; NHWC (TensorFlow-style exports) is detected from the channel axis.
        self.nhwc = shape[3] == 3 and shape[1] != 3
        h_dim, w_dim = (shape[1], shape[2]) if self.nhwc else (shape[2], shape[3])
        default_h, default_w = input_size or (640, 640)
        self.input_h = h_dim if isinstance(h_dim, int) and h_dim > 0 else default_h
        self.input_w = w_dim if isinstance(w_dim, int) and w_dim > 0 else default_w

        self.labels = self._load_labels(labels_path)

    # ------------------------------------------------------------------ labels
    def _load_labels(self, labels_path: Optional[str | Path]) -> list[str]:
        if labels_path and Path(labels_path).is_file():
            lines = Path(labels_path).read_text(encoding="utf-8").splitlines()
            names = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
            if names:
                return names

        # Ultralytics exports embed the class names in the ONNX metadata.
        raw = (self.session.get_modelmeta().custom_metadata_map or {}).get("names")
        if raw:
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, dict):
                    return [str(parsed[k]) for k in sorted(parsed, key=int)]
                if isinstance(parsed, (list, tuple)):
                    return [str(x) for x in parsed]
            except (ValueError, SyntaxError):
                pass
        return []

    def label_for(self, class_id: int) -> str:
        if 0 <= class_id < len(self.labels):
            return self.labels[class_id]
        return f"class_{class_id}"

    def describe(self) -> dict:
        return {
            "model_path": self.model_path,
            "input_size": [self.input_h, self.input_w],
            "model_format": self.model_format,
            "providers": self.providers,
            "classes": self.labels,
        }

    # -------------------------------------------------------------- preprocess
    def _preprocess(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        ratio = min(self.input_h / h, self.input_w / w)
        new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (w, h) else bgr

        dw, dh = (self.input_w - new_w) / 2, (self.input_h - new_h) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_VALUE)
        if padded.shape[0] != self.input_h or padded.shape[1] != self.input_w:
            padded = cv2.resize(padded, (self.input_w, self.input_h))

        rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = rgb[None] if self.nhwc else rgb.transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=np.float16 if self.fp16 else np.float32)
        return blob, ratio, (left, top)

    # ------------------------------------------------------------- postprocess
    def _decode(self, out: np.ndarray):
        """Return (xyxy boxes in model-input pixels, scores, class ids, needs_nms)."""
        out = np.asarray(out, dtype=np.float32)
        if out.ndim == 3:
            out = out[0]
        if out.ndim != 2:
            raise ValueError(f"Unexpected model output shape {out.shape}")

        fmt = self.model_format
        if fmt == "auto":
            if out.shape[1] == 6 and out.shape[0] <= 1000:
                fmt = "end2end"
            elif out.shape[0] > out.shape[1]:
                fmt = "yolov5"
            else:
                fmt = "yolov8"

        if fmt == "end2end":
            boxes, scores, cls = out[:, :4].copy(), out[:, 4], out[:, 5].astype(np.int64)
            return self._scale_normalised(boxes), scores, cls, False

        if fmt == "yolov8":
            pred = out.T  # (N, 4 + nc)
            cxcywh, cls_scores = pred[:, :4], pred[:, 4:]
            scores = cls_scores.max(axis=1)
        else:  # yolov5
            pred = out  # (N, 5 + nc)
            cxcywh, obj, cls_scores = pred[:, :4], pred[:, 4], pred[:, 5:]
            if cls_scores.shape[1] == 0:
                cls_scores = np.ones((pred.shape[0], 1), dtype=np.float32)
            scores = obj * cls_scores.max(axis=1)
        cls = cls_scores.argmax(axis=1).astype(np.int64)

        cxcywh = self._scale_normalised(cxcywh.copy())
        xyxy = np.empty_like(cxcywh)
        xyxy[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2
        xyxy[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2
        xyxy[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2
        xyxy[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2
        return xyxy, scores, cls, True

    def _scale_normalised(self, boxes: np.ndarray) -> np.ndarray:
        """Some exports (e.g. TensorFlow) emit 0-1 coordinates; convert them to pixels."""
        if boxes.size and float(np.abs(boxes).max()) <= 1.5:
            boxes *= np.array([self.input_w, self.input_h, self.input_w, self.input_h], dtype=np.float32)
        return boxes

    def _postprocess(self, out, ratio, pad, orig_w, orig_h, conf, iou) -> list[dict]:
        boxes, scores, cls, needs_nms = self._decode(out)

        mask = scores >= conf
        boxes, scores, cls = boxes[mask], scores[mask], cls[mask]
        if scores.size == 0:
            return []

        if scores.size > MAX_CANDIDATES:
            top = np.argsort(-scores)[:MAX_CANDIDATES]
            boxes, scores, cls = boxes[top], scores[top], cls[top]

        if needs_nms:
            # Offset boxes per class so that NMS only suppresses within the same class.
            offset = cls[:, None].astype(np.float32) * (float(boxes.max()) + 1.0)
            keep = nms(boxes + offset, scores, iou)[:MAX_DETECTIONS]
            boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        else:
            order = np.argsort(-scores)[:MAX_DETECTIONS]
            boxes, scores, cls = boxes[order], scores[order], cls[order]

        # Undo the letterbox: remove padding, undo scaling, clip to the original image.
        left, top_pad = pad
        boxes = boxes - np.array([left, top_pad, left, top_pad], dtype=np.float32)
        boxes /= ratio
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

        results = []
        for (x1, y1, x2, y2), score, c in zip(boxes, scores, cls):
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            results.append(
                {
                    "label": self.label_for(int(c)),
                    "class_id": int(c),
                    "confidence": round(float(score), 4),
                    "box": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                }
            )
        return results

    # ------------------------------------------------------------------ public
    def detect(self, bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> dict:
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        blob, ratio, pad = self._preprocess(bgr)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: blob})[0]
        t2 = time.perf_counter()
        detections = self._postprocess(out, ratio, pad, w, h, conf, iou)
        t3 = time.perf_counter()
        return {
            "width": w,
            "height": h,
            "inference_ms": round((t2 - t1) * 1000, 1),
            "total_ms": round((t3 - t0) * 1000, 1),
            "detections": detections,
        }
