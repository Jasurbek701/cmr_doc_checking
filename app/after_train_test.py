from ultralytics import YOLO

# Load trained model
model = YOLO("runs/classify/doc_classifier8/weights/best.pt")

# Run prediction on folder
results = model.predict(
    source="/app/test_after_train/cmr_photos",  # folder of images
    device="cpu"
)

# Print top-1 predictions
for r in results:
    probs = r.probs.top1conf.item()
    label = r.names[r.probs.top1]
    print(f"{r.path} -> {label} ({probs:.2f})")
