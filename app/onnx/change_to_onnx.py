from ultralytics import YOLO
model = YOLO("runs/classify/doc_classifier8/weights/best.pt")
model.export(format="onnx")
