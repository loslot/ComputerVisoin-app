import cv2
import numpy as np
import pytest


def make_jpeg(width=1280, height=720) -> bytes:
    img = np.full((height, width, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_health(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["classes"] == ["cat", "dog"]  # read from ONNX metadata
    assert body["input_size"] == [640, 640]


def test_image_detection_maps_back_to_original_coordinates(client):
    res = client.post("/api/detect/image", files={"file": ("a.jpg", make_jpeg(), "image/jpeg")})
    assert res.status_code == 200
    body = res.json()
    assert (body["width"], body["height"]) == (1280, 720)
    # NMS removed the duplicate and the conf threshold removed the weak box.
    assert len(body["detections"]) == 1
    det = body["detections"][0]
    assert det["label"] == "dog" and det["class_id"] == 1
    assert det["confidence"] == pytest.approx(0.9, abs=1e-3)
    for got, want in zip(det["box"], [400, 200, 800, 500]):
        assert got == pytest.approx(want, abs=2)


def test_confidence_threshold_filters(client):
    res = client.post("/api/detect/image?conf=0.95", files={"file": ("a.jpg", make_jpeg(), "image/jpeg")})
    assert res.status_code == 200
    assert res.json()["detections"] == []


def test_lower_threshold_with_high_iou_keeps_duplicates(client):
    res = client.post("/api/detect/image?conf=0.5&iou=1.0", files={"file": ("a.jpg", make_jpeg(), "image/jpeg")})
    assert len(res.json()["detections"]) == 2


def test_invalid_image_returns_400(client):
    res = client.post("/api/detect/image", files={"file": ("a.jpg", b"not an image", "image/jpeg")})
    assert res.status_code == 400


def test_video_detection(client, tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    for _ in range(12):
        writer.write(np.full((180, 320, 3), 128, dtype=np.uint8))
    writer.release()

    with open(path, "rb") as fh:
        res = client.post("/api/detect/video?stride=3", files={"file": ("clip.avi", fh, "video/x-msvideo")})
    assert res.status_code == 200, res.text
    body = res.json()
    assert (body["width"], body["height"]) == (320, 180)
    assert body["processed_frames"] == 4  # frames 0, 3, 6, 9
    assert [f["t"] for f in body["frames"]] == pytest.approx([0.0, 0.3, 0.6, 0.9])
    assert all(len(f["detections"]) == 1 for f in body["frames"])


def test_websocket_stream_and_live_threshold_update(client):
    frame = make_jpeg(640, 360)
    with client.websocket_connect("/ws/detect?conf=0.25&iou=0.45") as ws:
        ws.send_bytes(frame)
        first = ws.receive_json()
        assert len(first["detections"]) == 1

        ws.send_text('{"conf": 0.95}')
        ws.send_bytes(frame)
        second = ws.receive_json()
        assert second["detections"] == []

        ws.send_bytes(b"garbage")
        assert ws.receive_json() == {"skipped": True}
