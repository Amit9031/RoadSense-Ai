# RoadSense AI — Intelligent Road Hazard Detection, Risk Mapping & Road-Life Prediction System

**RoadSense AI** is a complete Capstone Project (Department of Computer Science and Engineering) that connects citizen smartphone reporting, **YOLOv8 computer vision**, **context-aware risk grading** (Open-Meteo rainfall + OpenStreetMap Overpass POIs/roads), **15m spatial deduplication**, **pavement life prediction (PCI/RUL)**, and **automated PDF work-order alerts** in one open-source platform.

---

## Key Features Implemented

- **Role-Based Portal (`index.html`)**: Dual access gateway for Citizens/Field Workers and Municipal Authority / PWD Engineers.
- **Citizen Reporter (`report.html`)**: Mobile/desktop photo capture with client-side resizing & EXIF stripping, live HTML5 Geolocation + draggable Leaflet GPS pin, YOLOv8 detection with annotated bounding-box preview, and AI-generated hazard description, safety advisory, and PWD complaint draft.
- **Authority Command Center (`dashboard.html`)**: Live Leaflet.js + OpenStreetMap Red-Zone map (`CRITICAL`, `HIGH`, `MODERATE`), toggleable **Road-Life (PCI/RUL)** road-segment overlays, repair status workflow (`ACTIVE` → `WORK_IN_PROGRESS` → `REPAIRED`), AI Civic Assistant, and downloadable **PDF Work-Order Generator**.
- **Backend & Spatial Persistence (`server.py`, `database.py`, `analytics.py`, `alerts.py`)**: FastAPI + SQLite database with automatic 15-meter Haversine/DBSCAN-style report clustering, Open-Meteo 24h rainfall integration, Overpass OSM proximity/road-class queries, and AASHTO-inspired PCI/RUL estimation.

---

## Project Structure

```text
RoadSense-Ai/
├── index.html                        # Role-based Portal Login
├── report.html                       # Citizen Hazard Capture, Live GPS & YOLOv8 Analysis UI
├── dashboard.html                    # Municipal Authority Red-Zone & Road-Life Command Center
├── server.py                         # FastAPI Backend & API Endpoints
├── database.py                       # SQLite Persistence & 15m Spatial Clustering
├── analytics.py                      # Open-Meteo, Overpass OSM, RSI, PCI/RUL & AI Assistant
├── alerts.py                         # PDF Work-Order Generator & Optional SMTP Dispatch
├── evaluate_and_predict.py           # YOLOv8 Validation & Sample Prediction Script
├── download_and_train.py             # Dataset Setup & YOLOv8 Training Pipeline
├── tests/
│   └── test_app.py                   # End-to-End Integration & API Test Suite
├── models/
│   └── best.pt                       # Fine-tuned YOLOv8s Pothole Detection Weights
├── dataset/                          # Separate Dataset Folder
│   ├── data.yaml
│   ├── road_hazard_text_dataset.csv  # Text/Tabular Hazard Complaint & Risk Dataset
│   ├── train/                        # 100 Annotated Training Images & Labels
│   └── valid/                        # 100 Annotated Validation Images & Labels
├── runs/eval/                        # Validation Confusion Matrix, PR & F1 Curves
└── static/                           # Prediction Outputs & Sample Assets
```

---

## Tech Stack

- **Frontend:** HTML5, Tailwind CSS, Vanilla JS, Lucide Icons, **Leaflet.js 1.9.4 + OpenStreetMap**, HTML5 Geolocation API
- **Backend:** Python 3.12, **FastAPI**, **Uvicorn**, Pydantic, Pillow, **SQLite3**
- **AI / Computer Vision:** **PyTorch**, **Ultralytics YOLOv8s**, OpenCV, Matplotlib (PDF work orders), optional Gemini/OpenAI LLM integration
- **Datasets (`dataset/`):** YOLOv8 Pothole Image Dataset (`Ryukijano/Pothole-detection-Yolov8`) + `road_hazard_text_dataset.csv`
- **External Free APIs:** **Open-Meteo Forecast API** (24h rainfall) & **OpenStreetMap Overpass API** (hospitals, schools, road class)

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

Open **`http://localhost:8085/`** in your browser (`/` login, `/report.html` reporter, `/dashboard.html` map dashboard, `/docs` Swagger API docs).

### Run Automated Tests

```bash
python3 -m pytest tests/test_app.py -v
```
*(Or run via unittest/test runner: `python3 -c "import tests.test_app as t; ..."`)*

---

## Team & Work Distribution

1. **Amit Ranjan** — AI/ML Model Training and Basic Frontend
2. **Dipanshu** — Backend and Database Development
3. **Mayank** — Frontend and Map Integration
4. **Akshaya** — Manual Reporting and LLM Integration
5. **Himanshu** — Data Collection, Testing and Documentation
