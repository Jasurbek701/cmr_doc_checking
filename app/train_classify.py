import os
import random
import shutil[]
from pathlib import Path
from ultralytics import YOLO
import    

# ---------------------------
# CONFIG
# ---------------------------
source_dir = Path("/app/img")       # contains cmr/ and noncmr/
dataset_dir = Path("/app/out_data") # output dataset folder
splits = ["train", "val", "test"]
split_ratio = [0.7, 0.2, 0.1]       # 70% train, 20% val, 10% test
classes = ["cmr", "noncmr"]

# ---------------------------
# PREPARE DATASET
# ---------------------------
if dataset_dir.exists():
    shutil.rmtree(dataset_dir)
for split in splits:
    for cls in classes:
        (dataset_dir / split / cls).mkdir(parents=True, exist_ok=True)

# Copy and split images
for cls in classes:
    imgs = list((source_dir / cls).glob("*.jpg"))
    random.shuffle(imgs)

    n = len(imgs)
    n_train = int(split_ratio[0] * n)
    n_val = int(split_ratio[1] * n)

    train_imgs = imgs[:n_train]
    val_imgs = imgs[n_train:n_train+n_val]
    test_imgs = imgs[n_train+n_val:]

    for img in train_imgs:
        shutil.copy(img, dataset_dir / "train" / cls / img.name)
    for img in val_imgs:
        shutil.copy(img, dataset_dir / "val" / cls / img.name)
    for img in test_imgs:
        shutil.copy(img, dataset_dir / "test" / cls / img.name)

print(f"✅ Dataset prepared at: {dataset_dir}")

# ---------------------------
# CREATE data.yaml
# ---------------------------
data_yaml = {
    "path": str(dataset_dir),
    "train": "train",
    "val": "val",
    "test": "test",
    "names": classes
}

yaml_path = dataset_dir / "data.yaml"
with open(yaml_path, "w") as f:
    yaml.safe_dump(data_yaml, f)

print(f"✅ data.yaml created at {yaml_path}")

# ---------------------------
# TRAIN YOLO CLASSIFIER
# ---------------------------
dataset_root = str(dataset_dir.resolve())  # /app/out_data
print(f"✅ Using dataset root: {dataset_root}")

model = YOLO("yolov8n-cls.pt")  # lightweight classifier model
model.train(
    data=dataset_root,  # point to dataset folder, not yaml
    epochs=50,
    imgsz=224,
    batch=16,
    name="doc_classifier"
)



