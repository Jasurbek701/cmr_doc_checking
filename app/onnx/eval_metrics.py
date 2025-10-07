import os
import glob
import yaml
import numpy as np
import onnxruntime as ort
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image

# --------------------------
# CONFIG
# --------------------------
MODEL_PATH = "/app/runs/classify/doc_classifier8/weights/best.onnx"
DATASET_PATH = "/app/test_after_train2"   # contains "cmr" and "noncmr"
DATA_YAML = "/app/out_data/data.yaml"     # path to training yaml

IMG_SIZE = 224  # must match training size

# --------------------------
# LOAD CLASS ORDER FROM YAML
# --------------------------
with open(DATA_YAML, "r") as f:
    data_cfg = yaml.safe_load(f)
class_names = data_cfg["names"]
print("Class order from YAML:", class_names)

# --------------------------
# LOAD ONNX MODEL
# --------------------------
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# --------------------------
# PREPROCESS FUNCTION
# --------------------------
def preprocess_image(path):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # HWC → CHW
    arr = np.expand_dims(arr, axis=0)   # add batch dim
    return arr

# --------------------------
# EVALUATION LOOP
# --------------------------
y_true, y_pred = [], []

for label, cname in enumerate(class_names):
    folder = os.path.join(DATASET_PATH, cname)
    files = glob.glob(os.path.join(folder, "*"))
    print(f"Found {len(files)} images in {cname}")
    for fpath in files:
        arr = preprocess_image(fpath)
        pred = session.run([output_name], {input_name: arr})[0]
        pred_class = int(np.argmax(pred))
        y_pred.append(pred_class)
        y_true.append(label)

# --------------------------
# METRICS
# --------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
