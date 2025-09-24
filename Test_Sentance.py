import cv2
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

# --- Load TrOCR model ---
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
model = VisionEncoderDecoderModel.from_pretrained(
    "microsoft/trocr-large-handwritten",
    use_safetensors=True
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# --- Read image ---
image_path = r"F:\TrainedHandwriting_Model\row21_col1 copy.png"
img = cv2.imread(image_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- Threshold for binary image ---
th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY_INV, 15, 8)

# --- Find contours for word segmentation ---
contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boxes = [cv2.boundingRect(c) for c in contours]

# --- Sort boxes left to right ---
boxes = sorted(boxes, key=lambda b: b[0])

# --- OCR each word ---
extracted_words = []
for (x, y, w, h) in boxes:
    if w < 10 or h < 10:  # skip tiny noise
        continue
    roi = img[y:y+h, x:x+w]
    pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values.to(device)
    generated_ids = model.generate(pixel_values, num_beams=5, early_stopping=True, max_length=128)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    extracted_words.append(text.strip())

# --- Join words ---
extracted_text = " ".join(extracted_words)
print("\nExtracted Text:")
print(extracted_text)
