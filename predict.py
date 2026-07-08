from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model(
    source="test/images",
    save=True,
    conf=0.25
)

print("Prediction completed")