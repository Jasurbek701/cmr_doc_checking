from ultralytics import YOLO

# Load trained YOLOv8 classifier
model = YOLO("runs/classify/doc_classifier8/weights/best.pt")

# Export to ONNX format
model.export(format="onnx")
