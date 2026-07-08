import os
import time
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from ultralytics import YOLO

MODEL_PATH = "runs/detect/train/weights/best.pt"
CSV_PATH = "readings.csv"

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
    "digit9": "9",
}

model = YOLO(MODEL_PATH)

st.title("LabVision AI")
st.write("Real-time multimeter monitoring, auto-logging, graphing, and report generation.")

experiment_name = st.text_input("Experiment Name", "Ohm's Law Experiment")
unit = st.selectbox("Unit", ["V", "mV", "A", "mA", "Ω", "kΩ", "Hz"])

def detect_reading_from_frame(frame):
    results = model(frame, conf=0.25)

    detections = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        x1 = float(box.xyxy[0][0])
        x1i, y1i, x2i, y2i = map(int, box.xyxy[0].tolist())

        if class_name in CLASS_MAP:
            symbol = CLASS_MAP[class_name]
            detections.append((x1, symbol))

            cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), (0, 255, 0), 2)
            cv2.putText(frame, class_name, (x1i, y1i - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    detections.sort(key=lambda x: x[0])
    reading = "".join(symbol for _, symbol in detections)

    cv2.putText(frame, f"Reading: {reading} {unit}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    return reading, frame

def save_reading(reading, image_path="webcam"):
    if not reading:
        return

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": experiment_name,
        "reading": reading,
        "unit": unit,
        "image": image_path
    }

    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(CSV_PATH, index=False)

def load_data():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        df["reading"] = pd.to_numeric(df["reading"], errors="coerce")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        return df
    return pd.DataFrame(columns=["timestamp", "experiment", "reading", "unit", "image"])

st.subheader("Real-Time Webcam Monitoring")

duration = st.number_input("Monitoring duration in seconds", min_value=5, max_value=300, value=30)
interval = st.number_input("Capture interval in seconds", min_value=1, max_value=10, value=1)

start = st.button("Start Monitoring")

video_placeholder = st.empty()
reading_placeholder = st.empty()
graph_placeholder = st.empty()
table_placeholder = st.empty()

if start:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Could not open webcam.")
    else:
        start_time = time.time()

        while time.time() - start_time < duration:
            ret, frame = cap.read()

            if not ret:
                st.error("Could not read frame from webcam.")
                break

            reading, annotated_frame = detect_reading_from_frame(frame)

            save_reading(reading)

            annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

            reading_placeholder.success(f"Latest Reading: {reading} {unit}")

            df = load_data()
            table_placeholder.dataframe(df.tail(10))

            if df["reading"].notna().sum() > 0:
                fig, ax = plt.subplots()
                ax.plot(df["timestamp"], df["reading"], marker="o")
                ax.set_xlabel("Time")
                ax.set_ylabel(f"Reading ({unit})")
                ax.set_title("Live Reading vs Time")
                plt.xticks(rotation=45)
                graph_placeholder.pyplot(fig)

            time.sleep(interval)

        cap.release()
        st.success("Monitoring completed.")

st.subheader("Upload Image Mode")

uploaded_file = st.file_uploader("Upload multimeter image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    os.makedirs("uploaded_images", exist_ok=True)
    image_path = os.path.join("uploaded_images", uploaded_file.name)

    with open(image_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    frame = cv2.imread(image_path)
    reading, annotated = detect_reading_from_frame(frame)

    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Image", use_container_width=True)
    st.success(f"Detected Reading: {reading} {unit}")

    if st.button("Save Uploaded Image Reading"):
        save_reading(reading, image_path)
        st.success("Saved to readings.csv")

st.subheader("Reading History")

df = load_data()

if len(df) > 0:
    st.dataframe(df)

    if df["reading"].notna().sum() > 0:
        fig, ax = plt.subplots()
        ax.plot(df["timestamp"], df["reading"], marker="o")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Reading ({unit})")
        ax.set_title("Reading vs Time")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    st.subheader("PDF Report")

    if st.button("Generate PDF Report"):
        report_path = "LabVision_Report.pdf"

        c = canvas.Canvas(report_path, pagesize=letter)
        c.setFont("Helvetica-Bold", 18)
        c.drawString(50, 750, "LabVision AI Report")

        c.setFont("Helvetica", 12)
        c.drawString(50, 720, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        c.drawString(50, 700, f"Experiment: {experiment_name}")
        c.drawString(50, 680, f"Total Readings: {len(df)}")

        if df["reading"].notna().sum() > 0:
            c.drawString(50, 660, f"Average Reading: {df['reading'].mean():.2f}")
            c.drawString(50, 640, f"Maximum Reading: {df['reading'].max():.2f}")
            c.drawString(50, 620, f"Minimum Reading: {df['reading'].min():.2f}")

        c.drawString(50, 590, "Recent Readings:")

        y = 570
        for _, row in df.tail(10).iterrows():
            c.drawString(
                50,
                y,
                f"{row['timestamp']} | {row['experiment']} | {row['reading']} {row['unit']}"
            )
            y -= 20

        c.save()

        with open(report_path, "rb") as f:
            st.download_button(
                "Download PDF Report",
                f,
                file_name="LabVision_Report.pdf",
                mime="application/pdf"
            )
else:
    st.info("No readings saved yet.")