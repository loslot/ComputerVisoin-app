import os
import shutil
from pathlib import Path

from ultralytics import YOLO

# Work inside the models folder so the downloaded weights and the ONNX file land here
os.chdir(Path(__file__).resolve().parent)

model = YOLO("yolov8s.pt")  # downloads automatically; also try yolov8n.pt (faster) or yolov8m.pt
onnx_file = model.export(
    format="onnx",
    imgsz=640,
    opset=12,
    simplify=True,
    dynamic=False,
    half=False,
    nms=False,
)

# Rename to the name your backend expects
shutil.move(onnx_file, "model.onnx")
print("Done: backend/models/model.onnx")