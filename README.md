 Automated Digital Instrument Reading using YOLOv8

Overview

This is a computer vision application that automatically detects and reads seven-segment digital instrument displays using a fine-tuned YOLOv8 model. The system supports image upload, webcam-based monitoring, experiment logging, live visualization, and automated report generation, reducing manual data recording during laboratory experiments.

⸻

Features

* Fine-tuned YOLOv8 Nano model for seven-segment digit and symbol detection.
* Automatic reconstruction of complete numerical readings from detected characters.
* Image upload and real-time webcam inference.
* Periodic webcam monitoring for continuous data collection.
* Automatic logging of readings to CSV.
* Interactive Streamlit dashboard.
* Live visualization of readings over time.
* Automatic experiment statistics (minimum, maximum, average).
* PDF report generation for laboratory experiments.

⸻

Tech Stack

* Python
* YOLOv8 (Ultralytics)
* OpenCV
* Streamlit
* Pandas
* Matplotlib
* Roboflow

⸻

Project Structure

.
├── app.py                  # Streamlit dashboard
├── train.py                # YOLOv8 training script
├── predict.py              # Image inference
├── read_meter.py           # Reading reconstruction logic
├── data.yaml               # Dataset configuration
├── uploaded_images/
├── webcam_images/
├── train/
├── valid/
├── test/
├── readings.csv
├── LabVision_Report.pdf
└── yolov8n.pt

⸻

How It Works

1. Capture an image from the webcam or upload an image.
2. YOLOv8 detects digits and symbols displayed on the instrument.
3. Detected characters are spatially ordered to reconstruct the complete numerical reading.
4. The reading is displayed on the dashboard.
5. Readings are logged into a CSV file.
6. The dashboard visualizes readings over time and generates experiment statistics.
7. A PDF report can be exported after the experiment.

⸻

Installation

Clone the repository:

git clone https://github.com/ansans07/Multimeter-OCR-YOLOv8.git
cd Multimeter-OCR-YOLOv8

Install dependencies:

pip install -r requirements.txt

⸻

Running the Application

Launch the Streamlit application:

streamlit run app.py

⸻

Model

* Architecture: YOLOv8 Nano
* Framework: Ultralytics YOLOv8
* Task: Seven-segment digit detection
* Training Dataset: Custom dataset annotated using Roboflow

⸻

Sample Workflow

* Upload an instrument image or use webcam monitoring.
* Detect digits from the display.
* Generate the numerical reading.
* Store readings in CSV.
* View live graphs and experiment statistics.
* Export a PDF report.

⸻

Future Improvements

* Support additional digital instrument types.
* Deploy as a web application.
* Cloud-based experiment logging.
* Multi-camera monitoring.
* Improved OCR for damaged or partially visible displays.

