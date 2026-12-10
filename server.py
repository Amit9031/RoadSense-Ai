"""RoadSense AI FastAPI Backend — YOLOv8 Inference, Spatial Clustering, Risk Mapping & Alerts."""

import io
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel

import alerts
import analytics
import database

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best.pt"
FALLBACK_MODEL = "yolov8n.pt"
ANNOTATED_DIR = BASE_DIR / "static" / "uploads"
RAW_UPLOAD_DIR = BASE_DIR / "uploads"

ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
RAW_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    yield


app = FastAPI(
    title="RoadSense AI Backend Engine",
    version="2.0.0",
    description="YOLOv8 Road Hazard Detection, Context-Aware Red Zone Mapping, and Road-Life Prediction API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

yolo_model = None


def get_model():
    """Lazy-load fine-tuned YOLOv8 weights with yolov8n fallback."""
    global yolo_model
    if yolo_model is None:
        from ultralytics import YOLO

        if MODEL_PATH.exists():
            yolo_model = YOLO(str(MODEL_PATH))
        else:
            yolo_model = YOLO(FALLBACK_MODEL)
    return yolo_model


def _draw_annotations(img: Image.Image, detections: list, out_path: Path) -> None:
    """Render bounding boxes onto image and save stripped-EXIF copy."""
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['class']} {int(det['confidence'] * 100)}%"
        draw.rectangle([x1, y1, x2, y2], outline="#ef4444", width=4)
        draw.rectangle([x1, max(0, y1 - 20), min(img.width, x1 + 150), y1], fill="#dc2626")
        draw.text((x1 + 4, max(0, y1 - 17)), label, fill="#ffffff")
    annotated.save(out_path, format="JPEG", quality=88)


class StatusUpdateRequest(BaseModel):
    status: str


class AssistantQueryRequest(BaseModel):
    question: str


class AlertDigestRequest(BaseModel):
    department: str = "Chief Engineer, Hazaribagh PWD & Municipal Corp"
    min_risk: float = 45.0


@app.get("/api/v1/health")
async def health_check():
    """System health and model availability check."""
    return {
        "status": "healthy",
        "model_weights_present": MODEL_PATH.exists(),
        "database_path": str(database.DB_PATH),
    }


@app.post("/api/v1/detect")
async def detect_hazard(
    image: UploadFile = File(...),
    latitude: float = Form(23.9961),
    longitude: float = Form(85.3642),
    notes: str = Form(""),
    manual_class: str = Form(""),
):
    """Run YOLOv8 inference, sanitize EXIF, fetch weather/OSM context, cluster, and grade risk."""
    contents = await image.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    # Resize huge phone photos to max 1280px & strip EXIF by re-encoding
    img.thumbnail((1280, 1280))
    width, height = img.size

    file_tag = f"hazard_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
    raw_path = RAW_UPLOAD_DIR / file_tag
    annotated_path = ANNOTATED_DIR / f"ann_{file_tag}"
    img.save(raw_path, format="JPEG", quality=90)

    # Run YOLOv8 prediction
    model = get_model()
    results = model.predict(source=str(raw_path), imgsz=640, conf=0.25, verbose=False)

    detections = []
    total_area_ratio = 0.0
    highest_conf = 0.0
    dominant_class = "pothole"

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = [round(float(x), 2) for x in box.xyxy[0].tolist()]
            bw = max(1.0, xyxy[2] - xyxy[0])
            bh = max(1.0, xyxy[3] - xyxy[1])
            box_area_ratio = round((bw * bh) / (width * height), 4)
            total_area_ratio += box_area_ratio

            raw_name = str(model.names.get(cls_id, "pothole"))
            cls_name = "pothole" if raw_name in {"0", "pothole"} else raw_name
            if conf > highest_conf:
                highest_conf = conf
                dominant_class = cls_name

            detections.append(
                {
                    "class": cls_name,
                    "confidence": round(conf, 3),
                    "bbox": xyxy,
                    "bbox_pct": [
                        round((xyxy[0] / width) * 100, 1),
                        round((xyxy[1] / height) * 100, 1),
                        round((bw / width) * 100, 1),
                        round((bh / height) * 100, 1),
                    ],
                    "area_ratio": box_area_ratio,
                }
            )

    if manual_class.strip():
        dominant_class = manual_class.strip().lower().replace(" ", "_")

    # If model finds no bounding box on an uploaded manual report, record manual/assisted fallback box
    auto_detected = len(detections) > 0
    if not detections:
        dominant_class = dominant_class or "road_damage"
        highest_conf = 0.72
        total_area_ratio = 0.06
        x1, y1, x2, y2 = int(width * 0.22), int(height * 0.30), int(width * 0.74), int(height * 0.76)
        detections.append(
            {
                "class": dominant_class,
                "confidence": highest_conf,
                "bbox": [x1, y1, x2, y2],
                "bbox_pct": [22.0, 30.0, 52.0, 46.0],
                "area_ratio": total_area_ratio,
                "note": "manual_assisted_region",
            }
        )

    annotated_url = f"/static/uploads/ann_{file_tag}"
    _draw_annotations(img, detections, annotated_path)

    # Contextual intelligence: Open-Meteo rainfall + Overpass OSM POI/road class
    rain_mm = analytics.fetch_open_meteo_rainfall(latitude, longitude)
    osm_ctx = analytics.fetch_osm_context(latitude, longitude)
    tf, traffic_desc = analytics.compute_traffic_factor(osm_ctx["road_type"])

    risk = analytics.compute_risk_score(
        confidence=highest_conf,
        area_ratio=total_area_ratio,
        rainfall_mm=rain_mm,
        traffic_factor=tf,
        poi_meters=osm_ctx["nearest_poi_meters"],
    )

    narrative = analytics.generate_hazard_narrative(
        damage_class=dominant_class,
        confidence=highest_conf,
        risk_score=risk["score"],
        risk_level=risk["level"],
        rainfall_mm=rain_mm,
        road_name=osm_ctx["road_name"],
        poi_text=osm_ctx["nearest_poi"],
        rul_months=2.4 if risk["level"] == "CRITICAL" else (6.8 if risk["level"] == "HIGH" else 16.5),
        notes=notes,
    )

    report_id, cluster_row, merged = database.upsert_report_and_cluster(
        lat=latitude,
        lon=longitude,
        raw_image_path=str(raw_path),
        annotated_image_url=annotated_url,
        detected_class=dominant_class,
        confidence=round(highest_conf, 3),
        bbox_area_ratio=round(total_area_ratio, 4),
        rainfall_mm=rain_mm,
        base_score=risk["score"],
        severity_label=risk["severity_label"],
        near_poi=osm_ctx["nearest_poi"],
        road_name=osm_ctx["road_name"],
        notes=notes,
        ai_description=narrative["description"],
        rul_calculator=analytics.compute_pci_and_rul,
    )

    return JSONResponse(
        {
            "status": "success",
            "report_id": report_id,
            "merged_into_existing_cluster": merged,
            "auto_detected": auto_detected,
            "dominant_class": dominant_class,
            "confidence": round(highest_conf, 3),
            "annotated_image_url": annotated_url,
            "detections": detections,
            "context": {
                "rainfall_24h_mm": rain_mm,
                "road_name": osm_ctx["road_name"],
                "road_type": osm_ctx["road_type"],
                "poi_proximity": osm_ctx["nearest_poi"],
                "osm_source": osm_ctx["source"],
                "traffic_factor": traffic_desc,
            },
            "risk_assessment": {
                "score": cluster_row["current_risk_score"],
                "level": cluster_row["risk_level"],
                "color": cluster_row["marker_color"],
                "predicted_rul_months": cluster_row["predicted_rul_months"],
                "recommended_sla": "< 48 hours" if cluster_row["risk_level"] == "CRITICAL" else "< 7 days",
                "cluster_id": cluster_row["id"],
                "report_count": cluster_row["report_count"],
                "factors": risk["factors"],
            },
            "ai_analysis": narrative,
        }
    )


@app.get("/api/v1/hazards")
async def get_hazards(
    status: str = Query("ALL"),
    min_risk: float = Query(0.0),
):
    """Return active red-zone hazard clusters from SQLite."""
    clusters = database.list_clusters(status_filter=status, min_risk=min_risk)
    return JSONResponse(clusters)


@app.get("/api/v1/map/redzones.geojson")
async def get_redzones_geojson(
    status: str = Query("ALL"),
    min_risk: float = Query(0.0),
):
    """Return hazard clusters as GeoJSON FeatureCollection for Leaflet."""
    clusters = database.list_clusters(status_filter=status, min_risk=min_risk)
    features = [
        {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [c["centroid_lon"], c["centroid_lat"]],
            },
            "properties": c,
        }
        for c in clusters
    ]
    return JSONResponse({"type": "FeatureCollection", "features": features})


@app.patch("/api/v1/hazards/{cluster_id}/status")
async def patch_hazard_status(cluster_id: str, payload: StatusUpdateRequest):
    """Update repair workflow status for a cluster."""
    try:
        updated = database.update_cluster_status(cluster_id, payload.status.upper())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Cluster not found")
    return JSONResponse({"status": "success", "cluster": updated})


@app.get("/api/v1/roads/pavement-life")
async def get_pavement_life():
    """Return road segments with PCI and Remaining Useful Life (RUL) as GeoJSON."""
    segments = database.list_road_segments()
    features = []
    for seg in segments:
        rul = seg["remaining_life_months"]
        color = "#dc2626" if rul < 6.0 else ("#f59e0b" if rul < 12.0 else "#10b981")
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": json.loads(seg["coordinates_json"]),
                },
                "properties": {
                    "id": seg["id"],
                    "road_name": seg["road_name"],
                    "road_type": seg["road_type"],
                    "estimated_pci": seg["estimated_pci"],
                    "remaining_life_months": rul,
                    "traffic_daily": seg["traffic_daily"],
                    "line_color": color,
                },
            }
        )
    return JSONResponse({"type": "FeatureCollection", "features": features})


@app.post("/api/v1/assistant/analyze")
async def assistant_analyze(payload: AssistantQueryRequest):
    """Interactive AI Civic Assistant for hazard queries and priority summaries."""
    clusters = database.list_clusters()
    segments = database.list_road_segments()
    answer = analytics.answer_assistant_query(payload.question, clusters, segments)
    return JSONResponse(answer)


@app.post("/api/v1/alerts/generate-digest")
async def generate_alert_digest(payload: AlertDigestRequest):
    """Compile prioritized Red Zones into a PDF work-order digest and log alert."""
    clusters = [
        c
        for c in database.list_clusters(min_risk=payload.min_risk)
        if c["status"] != "REPAIRED"
    ]
    if not clusters:
        clusters = database.list_clusters()

    digest = alerts.generate_pdf_work_order(clusters, payload.department)
    alert_row = database.log_alert(
        alert_type="WORK_ORDER_PDF",
        recipient_department=payload.department,
        status=digest["status"],
        cluster_ids=[c["id"] for c in clusters[:8]],
        summary_text=digest["summary_text"],
        pdf_url=digest["pdf_url"],
    )
    return JSONResponse(
        {
            "status": "success",
            "alert": alert_row,
            "pdf_url": digest["pdf_url"],
            "filename": digest["filename"],
            "zones_included": len(clusters[:8]),
        }
    )


@app.get("/api/v1/alerts")
async def get_alerts():
    """Return dispatched authority alerts history."""
    return JSONResponse(database.list_alerts())


@app.get("/")
async def root():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/index.html")
async def index_page():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/report.html")
async def report_page():
    return FileResponse(BASE_DIR / "report.html")


@app.get("/dashboard.html")
async def dashboard_page():
    return FileResponse(BASE_DIR / "dashboard.html")


app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8085)
