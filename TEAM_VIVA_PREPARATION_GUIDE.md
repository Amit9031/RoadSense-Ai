# Capstone Project Viva & Presentation Guide
**Project:** RoadSense AI — Road Hazard Detection and Red Zone Identification System  
**Department of Computer Science and Engineering | Mid-Term Status: ~55% Complete**

This guide gives each of the 5 team members:
1. **What to Speak ("What I Have Done")** — Ready-to-deliver first-person explanation.
2. **How I Have Done It** — Technical pipeline, tools, and files implemented.
3. **Essential Details to Remember** — Exact metrics, APIs, formulas, and architecture points.
4. **Likely Teacher Questions & Answers** — Including honest answers on what is completed vs. pending.

---

## 1. Amit Ranjan — *AI/ML Model Training and Basic Frontend*

### A. What I Have Done (Speak This First)
> "Sir/Ma'am, my responsibility is the **AI/ML hazard detection model** and the **basic upload/result frontend**. Till now, I have set up our Python deep-learning environment, prepared the road pothole dataset in YOLO format, integrated and evaluated a fine-tuned **YOLOv8** object detection model on genuine validation images, and connected it with the image upload and detection preview component in `report.html` so users can upload a road photo, run AI inference, and view the detected bounding box, confidence score, and severity classification."

### B. How I Have Done It (Step-by-Step)
1. **Environment & Framework:** Built a Python `3.12.15` environment with **PyTorch `2.15.0`**, **TorchVision `0.29.2`**, **Ultralytics YOLOv8 (`8.4.219`)**, and **OpenCV (`5.1.0.95`)**.
2. **Dataset Preprocessing:** Configured `data.yaml` and normalized YOLO label annotations (`class_id x_center y_center width height`) inside `dataset_real/` (`train/images` & `valid/images`).
3. **Model & Inference (`models/best.pt` & `evaluate_and_predict.py`):**
   - Used **YOLOv8s** (11.1M parameters, 72 fused layers) resized to `640×640` input resolution.
   - Calculated two signals from each bounding box: **Detection Confidence** and **Relative Bounding-Box Area Ratio** ($\text{Box Area} / \text{Image Area}$).
4. **Severity Classification Logic:**
   - Mapped model output + contextual factors into a 0–100 score categorized into **Low / Moderate ($< 45$)**, **Medium / High ($45–74$)**, and **High / Critical ($\ge 75$)**.
5. **Basic Frontend Component (`report.html`):**
   - Built the image drag/drop & camera upload preview box, sample hazard loader buttons, and dynamic bounding-box & confidence display overlay.

### C. Essential Things to Remember
* **Model Used:** YOLOv8s (You Only Look Once v8 Small), single-stage real-time object detector.
* **Why YOLOv8?** High speed on CPU (**46.8 ms per image**, ~21 FPS) without needing an expensive GPU server in production.
* **Evaluated Metrics on 100 Real Validation Images (286 instances):**
  * **Precision:** `58.23%`
  * **Recall:** `32.66%`
  * **mAP @ 0.50:** `36.93%`
  * **mAP @ 0.50:0.95:** `15.49%`
* **Test Image Proof:** Detected 1 pothole at `57.6%` confidence in test image 1, detected a cluster of 3 potholes (up to `85.5%` confidence) in test image 2, and produced `0` false positives on a clean road image.

### D. Likely Teacher Questions & Answers
* **Q1: Why is your Recall 32.66% and mAP@50 36.93% right now?**  
  **Ans:** "Currently this is our baseline single-class pothole model evaluated on 100 unseen validation images from Hugging Face/Roboflow. For the remaining 45% of our project, we will train on a larger multi-class dataset (like RDD2022) on Google Colab GPU for more epochs with data augmentation (glare/rain/brightness) to push precision and recall higher."
* **Q2: How do you decide whether severity is Low, Medium, or High?**  
  **Ans:** "We don't rely on confidence alone. We compute the damage severity $D_s$ using both **YOLO confidence** and **relative area ratio** ($\frac{\text{BBox Area}}{\text{Image Area}}$), and combine it with rainfall and road context to produce a 0–100 score. Scores below 45 are Moderate/Low, 45–74 are High/Medium, and 75+ are Critical/High."
* **Q3: Why did you choose YOLOv8 over Faster R-CNN or SSD?**  
  **Ans:** "Faster R-CNN is a two-stage detector which is accurate but slow on CPU. YOLOv8 is a single-stage anchor-free detector that runs in ~47 ms on a standard laptop CPU, making it ideal for a low-cost municipal system."

---

## 2. Dipanshu — *Backend and Database Development*

### A. What I Have Done (Speak This First)
> "Sir/Ma'am, I am handling the **Backend API and Database architecture**. Till now, I have built the **FastAPI** backend server in `server.py` running on Uvicorn, integrated the **YOLOv8 model** directly into the backend inference pipeline, connected the live **Open-Meteo Weather API** for 24-hour rainfall data, designed the complete relational + spatial **Database ER Schema**, and implemented our prototype API endpoints (`/api/v1/detect` and `/api/v1/hazards`) that handle image uploads, compute risk scores, and serve hazard records to the frontend."

### B. How I Have Done It (Step-by-Step)
1. **API Server (`server.py`):**
   - Built using **FastAPI `0.165.0`** + **Uvicorn `0.54.0`** with `CORSMiddleware` enabled and `python-multipart` for handling `multipart/form-data` image + GPS uploads.
2. **Backend-to-Model Integration:**
   - Lazy-loads `models/best.pt` via `get_model()` so the model stays cached in memory rather than reloading on every HTTP request.
   - Saves uploaded images to `uploads/`, runs `model.predict(imgsz=640, conf=0.25)`, and extracts bounding boxes and area ratios using **Pillow (`13.0.0`)**.
3. **Contextual Risk Engine:**
   - Fetches real-time 24-hour `precipitation_sum` from `api.open-meteo.com/v1/forecast` (`fetch_open_meteo_rainfall()`).
   - Computes the weighted **Risk Score**:  
     $$S = (0.40 \cdot D_s + 0.25 \cdot T_f + 0.20 \cdot R_f + 0.15 \cdot P_f) \times 10$$
4. **Database Design & Current Prototype Storage:**
   - Designed the 5-table spatial schema: `USERS`, `REPORTS`, `HAZARD_CLUSTERS`, `ROAD_SEGMENTS`, and `ALERTS`.
   - Currently using an in-memory store (`HAZARDS_DB`) and local disk storage (`uploads/`) for rapid mid-term prototyping; persistent SQLite/PostGIS migration is scheduled for the next phase.

### C. Essential Things to Remember
* **Endpoints Built:**
  * `POST /api/v1/detect` — Accepts `image`, `latitude`, `longitude`; runs YOLO + weather lookup + risk grading; returns JSON detections and inserts into `HAZARDS_DB`.
  * `GET /api/v1/hazards` — Returns all active hazard records for map rendering.
  * `GET /`, `/report.html`, `/dashboard.html` — Serves frontend pages via `FileResponse` and static assets via `StaticFiles`.
* **Why FastAPI over Flask?** FastAPI provides asynchronous request handling (`async def`), automatic Pydantic type validation, and built-in interactive Swagger API documentation at `/docs`.
* **Planned Database Upgrade:** Migrating `HAZARDS_DB` to **PostgreSQL + PostGIS** (or **SQLite + SpatiaLite**) with `ST_ClusterDBSCAN` ($\epsilon = 15\text{ meters}$) so duplicate reports at the same GPS spot merge into one cluster instead of creating duplicate pins.

### D. Likely Teacher Questions & Answers
* **Q1: Where are you storing the uploaded images and hazard data right now? Does it survive a server restart?**  
  **Ans:** "Uploaded images are stored physically in the `uploads/` directory. Currently, the hazard metadata is stored in an in-memory Python list (`HAZARDS_DB`) for fast prototype demonstration, which resets on restart. Our Database ER schema (`REPORTS`, `HAZARD_CLUSTERS`, `ROAD_SEGMENTS`) is already designed, and persisting it to SQLite/PostGIS is our next immediate step."
* **Q2: What happens if two citizens upload photos of the exact same pothole?**  
  **Ans:** "In our final database design, we use spatial clustering (`DBSCAN` with a 15-meter radius). Instead of creating two separate pins, co-located reports increment the `report_count` on the existing cluster and boost its risk score via $\log_2(1 + R_c)$."
* **Q3: What if the Open-Meteo weather API is down or there is no internet?**  
  **Ans:** "I added a `try-except` timeout fallback (`timeout=3s`) in `fetch_open_meteo_rainfall()` so the API gracefully falls back to a default pilot rainfall value (`18.4 mm`) without crashing the detection request."

---

## 3. Mayank — *Frontend and Map Integration*

### A. What I Have Done (Speak This First)
> "Sir/Ma'am, my role is **Main Frontend UI and Interactive Map Integration**. Till now, I have designed and built the three connected web interfaces—our landing/login portal (`index.html`), the citizen reporting page (`report.html`), and the authority map dashboard (`dashboard.html`). Using **Tailwind CSS** and **Leaflet.js with OpenStreetMap**, I implemented the interactive **Red Zone mapping system**, where hazards are plotted as color-coded, severity-scaled circle markers (Critical/Red, High/Amber, Moderate/Yellow) with filter controls, popups, and a priority triage queue."

### B. How I Have Done It (Step-by-Step)
1. **Portal & Navigation (`index.html`):**
   - Created a responsive, dark-themed civic-tech UI with **Tailwind CSS** and **Lucide Icons**.
   - Built role-switching tabs (`switchTab()`) for **Citizen / Field** vs. **Authority / PWD**, saving session role metadata in browser `localStorage`.
2. **Main Authority Map (`dashboard.html`):**
   - Integrated **Leaflet.js `1.9.4`** with free **OpenStreetMap** tile layers (`tile.openstreetmap.org/{z}/{x}/{y}.png`) centered on the Hazaribagh pilot (`23.9930, 85.3600`).
   - Used `L.layerGroup()` and `L.circleMarker()` so marker **color** and **radius** visually reflect severity:
     * **Critical ($\ge 75$):** Red (`#dc2626`), large radius (`28`)
     * **High ($45–74$):** Amber (`#f59e0b`), medium radius (`20`)
     * **Moderate ($< 45$):** Yellow (`#facc15`), small radius (`14`)
3. **Interactive Controls:**
   - Implemented `filterMap(level)` (`ALL`, `CRITICAL`, `HIGH`, `MODERATE`), `focusHazard(lat, lng)` to zoom into any prioritized road from the sidebar queue, and rich popups showing hazard type, score, report count, predicted Remaining Useful Life (RUL), and a "Dispatch Repair" action.

### C. Essential Things to Remember
* **Why Leaflet.js + OpenStreetMap instead of Google Maps?** Completely free and open-source; requires no API keys, billing accounts, or per-tile charges.
* **Color Coding & SLA Legend:**
  * Red (Critical > 75) → 48-hour repair SLA
  * Orange/Amber (High 45–74) → 7-day repair SLA
  * Yellow (Moderate < 45) → Routine cyclical maintenance
* **Current Limitation (What is Left):** Right now, `dashboard.html` renders a sample `hazards` array in JavaScript. Next, I will replace that static array with a `fetch('/api/v1/hazards')` call to Dipanshu's backend so every newly uploaded citizen report appears dynamically on the map in real time, and add road-segment line overlays (`LINESTRING`) for Road-Life visualization.

### D. Likely Teacher Questions & Answers
* **Q1: How does the map highlight Red Zones differently from normal hazards?**  
  **Ans:** "We use Leaflet `circleMarker` layers whose fill color and pixel radius scale directly with the Risk Score. Critical Red Zones get bright red (`#dc2626`) with a larger radius so engineers immediately spot dangerous clusters, and they can filter exclusively for Critical zones using the top filter bar."
* **Q2: Is the dashboard currently fetching live data from the backend?**  
  **Ans:** "Currently in our mid-term prototype, `report.html` calls the live backend `/api/v1/detect`, while `dashboard.html` displays pre-seeded pilot markers from a local JS array for UI demonstration. Connecting `dashboard.html` via `fetch('/api/v1/hazards')` is our immediate next integration task."
* **Q3: Is your frontend mobile-responsive for field workers?**  
  **Ans:** "Yes, using Tailwind's responsive grid classes (`grid-cols-1 lg:grid-cols-12`, `sm:`, `md:`), the layout automatically stacks into a single column on smartphones and expands into a split map + triage sidebar on desktop."

---

## 4. Akshaya — *Manual Reporting and LLM Integration*

### A. What I Have Done (Speak This First)
> "Sir/Ma'am, I am responsible for the **Manual Reporting workflow** (camera/image upload + GPS capture) and **LLM / Intelligent Description & Assistance integration**. Till now, I have implemented the citizen manual reporting flow in `report.html`—allowing users to capture a photo using a smartphone camera or upload an image, preview the pinned location on an embedded Leaflet mini-map, submit it via `FormData` to our backend, and view structured hazard analysis and authority alert summaries. On the LLM side, we have structured the automated hazard description and work-order summary templates, and our next step is integrating an open-source LLM API to convert raw detection outputs into human-readable civic descriptions and multilingual citizen guidance."

### B. How I Have Done It (Step-by-Step)
1. **Camera & Image Upload Workflow (`report.html`):**
   - Built an interactive dropzone triggering `<input type="file" id="imageInput" accept="image/*" capture="environment">`, which opens the rear camera directly on mobile browsers.
   - Implemented `previewImage()` via `FileReader` and `loadSample()` using `fetch()` + `Blob` conversion so both real camera shots and test samples construct a valid `File` object.
   - Wired `runAIAnalysis()` to pack the image + `latitude` + `longitude` into a `FormData` payload and `POST` it to `/api/v1/detect`.
2. **GPS Location Workflow:**
   - Added a GPS status badge and embedded Leaflet mini-map (`#miniMap`) showing the pinned coordinates (currently seeded to Hazaribagh pilot coordinates `23.9961°N, 85.3642°E`).
3. **Hazard Description, Analysis & Alert Summary Workflow:**
   - Currently, the system translates raw AI coordinates and weather numbers into structured, readable risk explanations (`"18.4 mm (Scouring Risk)"`, `"180m from Sadar Hospital"`, `"< 48 hours SLA"`) and generates a formatted PWD Work-Order alert summary (`dispatchAlertDigest()`).
   - **Planned LLM Integration (Remaining Work):** Connect a lightweight/free LLM (e.g., Gemini API / Groq / local Ollama) to take the JSON detection + weather + POI data and automatically draft natural-language complaint letters, safety tips for citizens (e.g., *"Avoid outer lane due to waterlogging"*), and bilingual (English/Hindi) summaries for local authorities.

### C. Essential Things to Remember
* **Why `capture="environment"`?** HTML5 attribute that tells mobile browsers to launch the **rear-facing camera** immediately instead of the selfie camera or just the file explorer.
* **What happens to privacy / EXIF data?** In our design, client-side sanitization / Pillow re-encoding strips sensitive device EXIF metadata (camera serial number, personal tags) while keeping only the needed location coordinates.
* **Be Honest & Clear on LLM Status (Important for 55% Mid-Term Review!):**
  * **Done:** Structured template-based hazard descriptions, risk reasoning breakdown, and manual reporting workflow (`report.html`).
  * **Left:** Connecting a live LLM endpoint for dynamic natural-language hazard descriptions, citizen chatbot/assistance, and automated email complaint drafting + wiring live `navigator.geolocation.getCurrentPosition()` instead of the pilot default GPS coordinates.

### D. Likely Teacher Questions & Answers
* **Q1: How are you capturing GPS location from the user's phone?**  
  **Ans:** "In the web app, we use the standard browser **HTML5 Geolocation API** (`navigator.geolocation.getCurrentPosition`). Right now in our local demo (`report.html`), `currentLat` and `currentLng` default to our Hazaribagh pilot test coordinates (`23.9961, 85.3642`) so it works reliably on desktop laptops without GPS hardware; we will enable live browser geolocation prompt + manual pin-drag fallback next."
* **Q2: Where is the LLM used in this project, and is it live right now?**  
  **Ans:** "We use YOLOv8 for *computer vision* (finding the pothole), while the **LLM layer** is designed for *natural language reasoning and assistance*—converting raw JSON outputs (e.g., `class=pothole, rain=18.4mm, near=Hospital`) into human-readable hazard severity descriptions, citizen safety advisories, and ready-to-send PWD complaint drafts. Currently at 55% completion, we have implemented rule-based/structured text summaries in the UI, and connecting the live LLM API endpoint is scheduled in the next phase."
* **Q3: Can a user report a hazard without internet or on a slow phone?**  
  **Ans:** "Our PWA design downscales images client-side before upload to reduce bandwidth, and adding an offline Service Worker queue is part of our remaining frontend enhancement."

---

## 5. Himanshu — *Data Collection, Testing and Documentation*

### A. What I Have Done (Speak This First)
> "Sir/Ma'am, I am responsible for **Data Collection, System Testing, the Map Risk Information Panel, and Project Documentation**. Till now, I have collected and verified an authentic open-source pothole dataset (`Ryukijano/Pothole-detection-Yolov8`) from Hugging Face/Roboflow, prepared the **Risk Information Panel & Triage Queue** on the map dashboard, executed quantitative evaluation testing on our YOLOv8 model across 100 validation images using `evaluate_and_predict.py`, verified our FastAPI endpoints, and authored our **System Design Document**, **Work Distribution Report**, and **Module-Wise Progress Report**."

### B. How I Have Done It (Step-by-Step)
1. **Dataset Collection & Verification:**
   - Sourced `Ryukijano/Pothole-detection-Yolov8` via `huggingface_hub` into `dataset_real/` (**100 training images + 100 validation images** with verified YOLO `.txt` bounding-box annotations).
   - Fixed `data.yaml` paths and verified label integrity across 286 ground-truth validation bounding boxes.
2. **Hazard Details & Risk Information Panel (`dashboard.html`):**
   - Contributed to the map's **Risk Grading Legend** (Critical > 75, High 45–74, Moderate < 45), **Prioritised Hazard Queue** sidebar showing Road Name, RSI Score, Report Count, and **Predicted Remaining Useful Life (RUL)** in months, plus the map marker popups.
3. **Model & API Testing (`evaluate_and_predict.py` & `static/predictions/`):**
   - Ran full validation benchmark (`model.val()`) and individual sample inference tests (`model.predict()`), generating annotated prediction images and `metrics_summary.json`.
   - Tested FastAPI startup and endpoint responses (`/api/v1/hazards` and `/api/v1/detect`).
4. **Project Documentation:**
   - Prepared `roadsense_ai_system_design.md` (architecture, formulas, ER diagram, timeline) and `MODULE_WISE_PROGRESS_REPORT.md` (~55% mid-term review tracking).

### C. Essential Things to Remember
* **Dataset Details:**
  * Source: Hugging Face (`Ryukijano/Pothole-detection-Yolov8`, Roboflow CC BY 4.0 export).
  * Split: 100 train images, 100 validation images (286 labeled pothole instances), plus test images.
* **Exact Validation Test Results Observed:**
  * **Precision:** `58.23%` | **Recall:** `32.66%` | **mAP@0.50:** `36.93%` | **Speed:** `46.8 ms/image`
  * Sample 1 (`0368_jpg`): 1 pothole detected (`57.6%` conf)
  * Sample 2 (`0215_jpg`): 3 potholes detected (`85.5%`, `84.6%`, `70.7%` conf)
  * Sample 3 (`0080_jpg`): 0 detections (confirmed no false positives on clean road)
* **What is Left in Testing & Data:**
  * Collecting multi-class images (**cracks & waterlogging** from RDD2022) and local **Hazaribagh** road test photos.
  * Conducting end-to-end integration tests (Upload → Database → Map refresh → Email alert) and physical field GPS accuracy testing.

### D. Likely Teacher Questions & Answers
* **Q1: How did you validate whether the AI model actually works on unseen images?**  
  **Ans:** "We wrote `evaluate_and_predict.py` to run Ultralytics validation on 100 unseen validation images containing 286 labeled potholes. We measured Precision (`58.23%`), Recall (`32.66%`), mAP@0.50 (`36.93%`), and inference speed (`46.8 ms` on CPU), and also verified visual output images saved in `static/predictions/`—including a clean road image where the model correctly gave zero false alarms."
* **Q2: What information is shown in the Hazard Details & Risk Information Panel?**  
  **Ans:** "Each hazard entry displays the location/road name, calculated Risk Score (0–100), severity badge (Critical/High/Moderate), type of damage, number of citizen reports, predicted Remaining Useful Life (RUL in months), and a 'Locate on Map' / 'Dispatch Repair' action."
* **Q3: Why do you only have pothole labels in the current dataset when the overview mentions cracks and damaged roads too?**  
  **Ans:** "For our 55% mid-term milestone, we prioritized building and testing the complete pipeline using a verified single-class pothole benchmark (`Ryukijano/Pothole-detection-Yolov8`). In the next phase, I will expand the dataset with multi-class annotations (alligator cracks, longitudinal cracks, and waterlogging) from the RDD2022 dataset so Amit can re-train the model for all hazard types."

---

## Quick Team Coordination Cheat-Sheet (Before Entering the Viva Room)

| Question from Teacher | Who Answers? | Core Takeaway |
| :--- | :--- | :--- |
| *"Show me the AI accuracy and how it classifies severity."* | **Amit Ranjan** | YOLOv8s (`58.23%` Precision, `46.8 ms` CPU); Severity uses **Box Area Ratio + Confidence + Context**. |
| *"How does the image reach the model and where is data saved?"* | **Dipanshu** | FastAPI `POST /api/v1/detect` + Open-Meteo API; currently in-memory `HAZARDS_DB` + `uploads/`, migrating to PostGIS + DBSCAN. |
| *"How are Red Zones plotted and highlighted?"* | **Mayank** | Leaflet.js + OSM; `circleMarker` color & radius scale with score (`#dc2626` red, `#f59e0b` amber, `#facc15` yellow). |
| *"How does manual reporting & LLM assistance work?"* | **Akshaya** | `report.html` HTML5 rear camera + `FormData` + GPS mini-map; structured summaries now, live LLM API next. |
| *"Where did the dataset come from & how did you test it?"* | **Himanshu** | Hugging Face `Pothole-detection-Yolov8` (100 train/100 val); `evaluate_and_predict.py` verified detections & 0 false positives on clean road. |
