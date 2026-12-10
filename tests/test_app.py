"""End-to-end automated test suite for RoadSense AI backend, spatial clustering, RUL, and PDF alerts."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import database
import server


def run_end_to_end_pipeline(tmp_dir: Path) -> None:
    test_db = tmp_dir / "test_roadsense.db"
    with patch.object(database, "DB_PATH", test_db):
        with TestClient(server.app) as client:
            # 1. Health & HTML pages
            r_health = client.get("/api/v1/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "healthy"

            for page in ["/", "/report.html", "/dashboard.html"]:
                resp = client.get(page)
                assert resp.status_code == 200

            # 2. Seeded hazards & GeoJSON & Pavement Life
            r_haz = client.get("/api/v1/hazards")
            assert r_haz.status_code == 200
            assert len(r_haz.json()) >= 4

            r_geo = client.get("/api/v1/map/redzones.geojson")
            assert r_geo.status_code == 200
            assert r_geo.json()["type"] == "FeatureCollection"

            r_roads = client.get("/api/v1/roads/pavement-life")
            assert r_roads.status_code == 200
            assert len(r_roads.json()["features"]) >= 4

            # 3. Run real YOLOv8 inference on genuine dataset image
            sample_img = next((BASE_DIR / "dataset" / "valid" / "images").glob("*.jpg"))
            with open(sample_img, "rb") as img_file:
                r_det1 = client.post(
                    "/api/v1/detect",
                    files={"image": (sample_img.name, img_file, "image/jpeg")},
                    data={"latitude": "23.9910", "longitude": "85.3600", "notes": "Test pothole report"},
                )
            assert r_det1.status_code == 200
            d1 = r_det1.json()
            assert d1["status"] == "success"
            assert d1["merged_into_existing_cluster"] is False
            assert "ai_analysis" in d1 and "complaint_draft" in d1["ai_analysis"]
            cluster_id = d1["risk_assessment"]["cluster_id"]

            # 4. Upload second report ~5 meters away -> verify 15m spatial deduplication merges it
            with open(sample_img, "rb") as img_file:
                r_det2 = client.post(
                    "/api/v1/detect",
                    files={"image": (sample_img.name, img_file, "image/jpeg")},
                    data={"latitude": "23.99104", "longitude": "85.36003", "notes": "Duplicate nearby report"},
                )
            assert r_det2.status_code == 200
            d2 = r_det2.json()
            assert d2["merged_into_existing_cluster"] is True
            assert d2["risk_assessment"]["cluster_id"] == cluster_id
            assert d2["risk_assessment"]["report_count"] == 2

            # 5. Update repair status
            r_patch = client.patch(
                f"/api/v1/hazards/{cluster_id}/status",
                json={"status": "WORK_IN_PROGRESS"},
            )
            assert r_patch.status_code == 200
            assert r_patch.json()["cluster"]["status"] == "WORK_IN_PROGRESS"

            # 6. AI Civic Assistant query
            r_asst = client.post(
                "/api/v1/assistant/analyze",
                json={"question": "Which roads are critical and need repair?"},
            )
            assert r_asst.status_code == 200
            assert "critical" in r_asst.json()["answer"].lower()

            # 7. Generate PDF Work-Order Digest
            r_pdf = client.post(
                "/api/v1/alerts/generate-digest",
                json={"department": "PWD Hazaribagh", "min_risk": 45.0},
            )
            assert r_pdf.status_code == 200
            pdf_url = r_pdf.json()["pdf_url"]
            pdf_file = BASE_DIR / pdf_url.lstrip("/")
            assert pdf_file.exists()
            assert pdf_file.read_bytes().startswith(b"%PDF")

            # Cleanup generated test PDF & annotated uploads
            pdf_file.unlink(missing_ok=True)
            for p in [d1.get("annotated_image_url"), d2.get("annotated_image_url")]:
                if p:
                    (BASE_DIR / p.lstrip("/")).unlink(missing_ok=True)


def test_end_to_end_pipeline(tmp_path):
    run_end_to_end_pipeline(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run_end_to_end_pipeline(Path(tmp))
    print("ALL ROADSENSE AI END-TO-END TESTS PASSED!")
