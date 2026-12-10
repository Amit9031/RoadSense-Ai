# RoadSense AI — Module-Wise Project Progress Report

**Project Title:** RoadSense AI – Intelligent Road Hazard Detection, Risk Mapping, and Road-Life Prediction System  
**Pilot Area:** Hazaribagh Urban & Highway Network, Jharkhand  
**Report Date:** December 9, 2026  
**Overall Project Completion:** **55%** (Mid-Term Prototype Stage)

---

## 1. Executive Summary (Module-Wise Completion Overview)

| Module ID | Module Name | Completion % | Current Stage |
| :---: | :--- | :---: | :--- |
| **M1** | System Design & Data Collection | **75%** | Design finalized; pothole dataset acquired; weather API integrated |
| **M2** | AI Damage Detection (YOLOv8) | **70%** | Single-class pothole detection & evaluation working; multi-class pending |
| **M3** | Citizen Portal, Reporting UI & Mapping | **75%** | Login, capture UI & Leaflet map built; live GPS & API sync pending |
| **M4** | Context-Aware Risk Scoring & Red-Zone Grading | **55%** | RSI formula & live rainfall wired; live traffic & POI queries pending |
| **M5** | Road-Life Estimation (PCI & RUL Prediction) | **40%** | Mathematical model defined & basic RUL thresholds added; full decay pending |
| **M6** | Spatial Database & Report Deduplication | **30%** | ER schema designed & in-memory store active; PostGIS & DBSCAN pending |
| **M7** | Automated Alerts, Testing & Field Validation | **40%** | Model metrics tested & UI alert button built; email/PDF & field tests pending |
| **TOTAL** | **Overall Project Completion (Average)** | **55%** | **Functional Core Prototype — Ready for Mid-Term Evaluation** |

---

## 2. Detailed Module-Wise Breakdown

### Module 1: System Design & Data Collection — **75% Done | 25% Left**
* **Work Done (75%):**
  * Completed full end-to-end system architecture, workflow diagrams, API specification, and ER schema in `roadsense_ai_system_design.md`.
  * Downloaded and structured the authentic **YOLOv8 Pothole Dataset** (`Ryukijano/Pothole-detection-Yolov8` from Hugging Face / Roboflow Universe) containing 100 training images and 100 validation images in `dataset_real/`.
  * Integrated live 24-hour precipitation fetching from the **Open-Meteo API** (`api.open-meteo.com/v1/forecast`).
* **Work Left (25%):**
  * Extract the Hazaribagh pilot road network (`highway` tags) and critical infrastructure nodes (hospitals and schools) from **OpenStreetMap via Overpass API**.
  * Expand the image dataset with annotated multi-class samples (`alligator_crack`, `longitudinal_crack`, `waterlogging`) from public benchmarks such as RDD2022.

---

### Module 2: AI Damage Detection Module (YOLOv8) — **70% Done | 30% Left**
* **Work Done (70%):**
  * Set up Python `3.12.15` virtual environment with **PyTorch `2.15.0`**, **TorchVision `0.29.2`**, **Ultralytics YOLOv8 (`8.4.219`)**, and **OpenCV `5.1.0.95`**.
  * Integrated fine-tuned **YOLOv8s** weights (`models/best.pt`, 11.1M parameters) and configured `yolov8n.pt` fallback.
  * Built real-time inference endpoint `POST /api/v1/detect` in `server.py`, computing bounding boxes, confidence scores, and bounding-box area ratios.
  * Evaluated baseline accuracy on 100 validation images (286 instances) using `evaluate_and_predict.py`:
    * **Precision ($P$):** `58.23%`
    * **Recall ($R$):** `32.66%`
    * **mAP @ 0.50:** `36.93%`
    * **CPU Inference Speed:** `46.8 ms` per image
* **Work Left (30%):**
  * Re-train/fine-tune the model on Google Colab T4 GPU with more epochs and augmented multi-class road damage data to raise Recall and mAP@50 above 75%.
  * Add detection classes beyond `pothole` (`alligator_crack`, `longitudinal_crack`, `waterlogging`, `ravelling_rutting`).
  * Export the final trained weights to **ONNX Runtime** (`best.onnx`) for optimized low-memory deployment and add a low-confidence (`< 0.50`) manual review queue.

---

### Module 3: Citizen Portal, Reporting UI & Mapping — **75% Done | 25% Left**
* **Work Done (75%):**
  * Built a responsive 3-page web interface using **HTML5**, **Tailwind CSS**, **Lucide Icons**, and **Leaflet.js `1.9.4` + OpenStreetMap**:
    * `index.html`: Role-based login & access portal (*Citizen / Field* and *Authority / PWD*).
    * `report.html`: Camera/file upload dropzone, sample loaders, mini-map preview, and live `/api/v1/detect` API integration showing detected bounding boxes and risk scores.
    * `dashboard.html`: Municipal Command Center map with Critical/High/Moderate filter buttons, severity-scaled markers, and priority hazard triage list.
  * Connected FastAPI static serving (`server.py` on port `8085`) so all pages and APIs run from one server.
* **Work Left (25%):**
  * Replace pilot default coordinates in `report.html` (`23.9961, 85.3642`) with live browser **HTML5 Geolocation API** (`navigator.geolocation.getCurrentPosition`) and client-side EXIF privacy stripping.
  * Connect `dashboard.html` dynamically to `GET /api/v1/hazards` (currently renders a static JavaScript `hazards` array) so newly submitted citizen reports appear automatically on the authority map.
  * Add PWA manifest and offline Service Worker caching for low-network areas.

---

### Module 4: Context-Aware Risk Assessment & Red-Zone Grading — **55% Done | 45% Left**
* **Work Done (55%):**
  * Formulated the weighted **Road Severity Index ($RSI$)** scoring equation combining damage severity ($D_s$), traffic factor ($T_f$), rainfall factor ($R_f$), proximity factor ($P_f$), and report count multiplier ($R_c$):
    $$S = \left( 0.40 \cdot D_s + 0.25 \cdot T_f + 0.20 \cdot R_f + 0.15 \cdot P_f \right) \times \log_2(1 + R_c)$$
  * Implemented live **Open-Meteo** 24-hour rainfall integration inside `server.py` (`fetch_open_meteo_rainfall()`).
  * Implemented automatic grading into **Critical ($\ge 75$)**, **High ($45 - 74$)**, and **Moderate ($< 45$)** tiers with corresponding map colors and repair SLAs.
* **Work Left (45%):**
  * Replace the placeholder/fixed traffic factor (`tf = 4.5`) with dynamic estimation using OpenStreetMap road hierarchy (`primary`, `secondary`, `residential`) and time-of-day diurnal traffic patterns.
  * Replace the fixed proximity factor (`pf = 4.5`) with real spatial distance calculations (`<= 200m`, `200–500m`, `> 500m`) to nearby hospitals and schools fetched via Overpass API.
  * Integrate the report cluster multiplier $\log_2(1 + R_c)$ directly into the backend scoring formula once clustering is enabled.

---

### Module 5: Road-Life Estimation (PCI & RUL Prediction) — **40% Done | 60% Left**
* **Work Done (40%):**
  * Designed the empirical **Pavement Condition Index (PCI)** deterioration model and **Remaining Useful Life (RUL)** formula in the system design.
  * Implemented tier-based RUL output in `server.py` (`2.4`, `6.8`, and `16.5` months) and RUL indicators in the `dashboard.html` triage queue.
* **Work Left (60%):**
  * Implement road-segment-level PCI tracking (`estimated_pci` and `remaining_life_months` per OSM way ID) rather than per-report static estimates.
  * Code the cumulative distress deduct-value formula incorporating annual rainfall ($P_{\text{annual}}$) and daily traffic load ($T_{\text{daily}}$) to forecast monthly degradation curves.
  * Render color-coded road line overlays (`LINESTRING`) on the Leaflet map showing road health across Hazaribagh streets.

---

### Module 6: Spatial Database & Report Deduplication — **30% Done | 70% Left**
* **Work Done (30%):**
  * Designed the full relational/spatial ER schema (`USERS`, `REPORTS`, `HAZARD_CLUSTERS`, `ROAD_SEGMENTS`, `ALERTS`).
  * Created a working in-memory hazard store (`HAZARDS_DB`) and local upload directory (`uploads/`) in `server.py` to support live API testing and prototype demonstrations.
* **Work Left (70%):**
  * Migrate `HAZARDS_DB` from volatile in-memory Python lists to a persistent **SQLite + SpatiaLite** or **PostgreSQL + PostGIS** database so reports persist across server restarts.
  * Implement **DBSCAN spatial clustering** ($\epsilon = 15\text{ meters}$) / `ST_ClusterDBSCAN` so multiple citizen photos of the same pothole merge into a single Red Zone cluster and increment its `report_count`.
  * Add pilot-area geofencing and upload rate limiting to prevent spam or out-of-bounds submissions.

---

### Module 7: Automated Alerts, Testing & Field Validation — **40% Done | 60% Left**
* **Work Done (40%):**
  * Created the Authority Alert Generator UI card and dispatch trigger button in `dashboard.html` (`dispatchAlertDigest()`).
  * Verified `/api/v1/detect` and `/api/v1/hazards` endpoints and validated YOLOv8 inference outputs across sample road images (`static/predictions/`).
* **Work Left (60%):**
  * Implement real backend endpoint `POST /api/v1/alerts/generate-digest` using Python `smtplib` and **WeasyPrint** to compile PDF work orders (with photos, GPS links, and severity scores) and email them to PWD/Municipal authorities.
  * Perform end-to-end field testing in Hazaribagh on real mobile devices to measure GPS accuracy, mobile camera upload reliability, and risk-grading accuracy across simulated and real test cases.

---

## 3. Technology Stack Used vs. Pending

| Layer | Currently Implemented | Remaining to Integrate |
| :--- | :--- | :--- |
| **Frontend** | HTML5, Tailwind CSS, Vanilla JS, Leaflet.js `1.9.4`, OpenStreetMap tiles, Lucide Icons | Live HTML5 Geolocation wiring, dynamic `/api/v1/hazards` fetch in dashboard, PWA Service Worker |
| **Backend** | Python `3.12.15`, FastAPI `0.165.0`, Uvicorn `0.54.0`, Pydantic `2.14.4`, Pillow `13.0.0` | Background task queue (`BackgroundTasks`), rate limiter, SMTP + WeasyPrint PDF alert generator |
| **AI / ML** | PyTorch `2.15.0`, Ultralytics YOLOv8 (`8.4.219`), OpenCV `5.1.0.95`, Hugging Face Hub `2.5.0` | Multi-class RDD2022 fine-tuning on Colab GPU, ONNX Runtime export |
| **External APIs** | Open-Meteo Forecast API (24h rainfall) | Overpass API (OSM road class, hospitals, schools) |
| **Database** | In-memory Python store (`HAZARDS_DB`) + local file storage (`uploads/`) | SQLite + SpatiaLite or PostgreSQL + PostGIS (`ST_ClusterDBSCAN`) |

---

## 4. Next Immediate Action Plan (Remaining 45% Roadmap)

1. **Database & Clustering (Week 1):** Set up SQLite/PostGIS schema and implement 15m DBSCAN report clustering.
2. **Dynamic Map & Live GPS (Week 2):** Enable live `navigator.geolocation` in `report.html` and connect `dashboard.html` to `/api/v1/hazards`.
3. **OSM Context & Road-Life Curve (Week 3):** Integrate Overpass API for school/hospital distances and road-segment PCI decay calculation.
4. **Multi-Class Training & Alert Dispatch (Week 4):** Fine-tune YOLOv8 for cracks + waterlogging, wire SMTP/PDF work-order emails, and complete Hazaribagh pilot field validation.
