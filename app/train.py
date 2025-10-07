from ultralytics import YOLO

model = YOLO("yolov8s.pt")
model.train(
    data="dataset/data.yaml",
    epochs=80,
    imgs = 1280,
    batch = 8, 
    device = "cuda",
    amp = True,
    project = "cmr_seals",
    name = "run1"
)