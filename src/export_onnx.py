from ultralytics import YOLO

# Nano model load karein (fast & lightweight)
model = YOLO("yolo11n.pt")

# ONNX format mein export karein
model.export(format="onnx", imgsz=640)
print("Model successfully exported to yolo11n.onnx!")
