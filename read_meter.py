from ultralytics import YOLO
import pandas as pd
from datetime import datetime
import os

model = YOLO("runs/detect/train/weights/best.pt")

CLASS_MAP = {
    "digit-": "-",
    "digit.": ".",
    "digit0": "0",
    "digit1": "1",
    "digit2": "2",
    "digit3": "3",
    "digit4": "4",
    "digit5": "5",
    "digit6": "6",
    "digit7": "7",
    "digit8": "8",
    "digit9": "9"
}

image_path = "test/images/IMG_20240726_111357_jpg.rf.3226b7cfec66365f4bc56ad871dceb34.jpg"

results = model(image_path, conf=0.25)

detections = []

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    class_name = model.names[cls_id]
    x1 = float(box.xyxy[0][0])

    detections.append((x1, CLASS_MAP[class_name]))

detections.sort(key=lambda x: x[0])

reading = "".join(symbol for _, symbol in detections)

print("Detected Reading:", reading)

# csv part

csv_path = "readings.csv"

row = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "reading": reading
}

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
else:
    df = pd.DataFrame([row])

df.to_csv(csv_path, index=False)

print("Saved to readings.csv")