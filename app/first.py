import torch
from paddleocr import PaddleOCR

print("Torch CUDA available:", torch.cuda.is_available())

ocr = PaddleOCR(use_angle_cls=True, lang='en')
print("PaddleOCR initialized successfully.")
