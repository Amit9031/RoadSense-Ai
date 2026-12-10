# RoadSense AI — Intelligent Road Hazard Detection, Risk Mapping & Road-Life Prediction System

**RoadSense AI** is a Capstone Project (Department of Computer Science and Engineering) that combines **YOLOv8 computer vision**, **context-aware risk grading**, **OpenStreetMap + Leaflet.js Red-Zone mapping**, and **pavement life prediction** into a unified, open-source road hazard reporting and municipal triage platform.

---

## Project Structure

```text
RoadSense-Ai/
├── index.html                        # Role-based Portal Login (Citizen / Field & Authority / PWD)
├── report.html                       # Citizen Hazard Capture, GPS & Live YOLOv8 Analysis UI
├── dashboard.html                    # Municipal Authority Leaflet.js Red-Zone Command Center
├── server.py                         # FastAPI Backend, YOLOv8 Inference & Open-Meteo Weather API
├── evaluate_and_predict.py           # Model Validation & Sample Prediction Script
├── download_and_train.py             # Dataset Setup & YOLOv8 Training Pipeline
├── requirements.txt                  # Python Dependencies
├── models/
│   └── best.pt                       # Fine-tuned YOLOv8s Pothole Detection Weights
├── dataset/                          # Separate Dataset Folder (YOLOv8 Format)
│   ├── data.yaml
│   ├── train/                        # 100 Annotated Training Images & Labels
│   └── valid/                        # 100 Annotated Validation Images & Labels
├── runs/eval/                        # Validation Confusion Matrix, PR & F1 Curves
├── static/                           # Prediction Outputs & Sample Assets
├── MODULE_WISE_PROGRESS_REPORT.md    # Module-wise Completion Report (~55% Mid-Term Status)
└── TEAM_VIVA_PREPARATION_GUIDE.md    # Team Member Viva & Technical Guide
```

---

## Tech Stack

- **Frontend:** HTML5, Tailwind CSS, Vanilla JS, Lucide Icons, **Leaflet.js 1.9.4 + OpenStreetMap**
- **Backend:** Python 3.12, **FastAPI**, **Uvicorn**, Pydantic, Pillow
- **AI / Computer Vision:** **PyTorch**, **Ultralytics YOLOv8s**, OpenCV
- **Dataset:** YOLOv8 Pothole Detection Dataset (`dataset/` — sourced from `Ryukijano/Pothole-detection-Yolov8`)
- **External Data:** **Open-Meteo Forecast API** (live 24-hour rainfall)

---

## Model Evaluation Summary

Evaluated on 100 validation images (286 ground-truth instances) via `evaluate_and_predict.py`:

- **Precision (P):** `58.23%`
- **Recall (R):** `32.66%`
- **mAP @ 0.50:** `36.93%`
- **CPU Inference Speed:** `~46.8 ms/image`

---

## How to Run Locally

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI server
python3 server.py
```

Open **`http://localhost:8085/`** in your browser:
- **`/`** — Portal Login (`index.html`)
- **`/report.html`** — Citizen Photo Capture & Live AI Detection
- **`/dashboard.html`** — Authority Red-Zone Map & Triage Queue
- **`/docs`** — FastAPI Swagger API Docs

---

## Team & Work Distribution

1. **Amit Ranjan** — AI/ML Model Training and Basic Frontend
2. **Dipanshu** — Backend and Database Development
3. **Mayank** — Frontend and Map Integration
4. **Akshaya** — Manual Reporting and LLM Integration
5. **Himanshu** — Data Collection, Testing and Documentation
