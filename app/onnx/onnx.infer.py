import onnxruntime as ort
import numpy as np
import cv2
import os


# Path to ONNX model
onnx_model = "runs/classify/doc_classifier8/weights/best.onnx"

print("Available ONNX providers:", ort.get_available_providers())
session = ort.InferenceSession(onnx_model, providers=["CPUExecutionProvider"])
print("Using providers:", session.get_providers())

# Create ONNX Runtime session
session = ort.InferenceSession(onnx_model)

# Get input/output names
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Class names (order same as training)
class_names = ["cmr", "noncmr"]

# Folder with test images
test_dir = "test_after_train/cmr_photos"

for file in os.listdir(test_dir):
    if file.lower().endswith(".jpg"):
        img_path = os.path.join(test_dir, file)
        img = cv2.imread(img_path)

        # Preprocess (resize 224x224, normalize 0-1)
        img_resized = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        img_input = np.transpose(img_norm, (2, 0, 1))  # CHW
        img_input = np.expand_dims(img_input, axis=0)  # NCHW

        # Run inference
        preds = session.run([output_name], {input_name: img_input})[0]
        pred_class = np.argmax(preds, axis=1)[0]
        confidence = preds[0][pred_class]

        print(f"{file} → {class_names[pred_class]} ({confidence:.2f})")
