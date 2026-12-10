"""SQLite spatial persistence and 15m report deduplication for RoadSense AI."""

import json
import math
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "roadsense.db"


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@contextmanager
def get_conn():
    """Yield a SQLite connection with row dictionary access."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create schema tables and seed initial Hazaribagh pilot records if empty."""
    with get_conn() as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS road_segments (
                id TEXT PRIMARY KEY,
                osm_way_id TEXT,
                road_name TEXT NOT NULL,
                road_type TEXT NOT NULL,
                coordinates_json TEXT NOT NULL,
                traffic_daily INTEGER NOT NULL,
                annual_rainfall_mm REAL NOT NULL,
                estimated_pci REAL NOT NULL,
                remaining_life_months REAL NOT NULL,
                last_assessed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS hazard_clusters (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                centroid_lat REAL NOT NULL,
                centroid_lon REAL NOT NULL,
                highest_severity TEXT NOT NULL,
                damage_type TEXT NOT NULL,
                report_count INTEGER NOT NULL DEFAULT 1,
                current_risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                marker_color TEXT NOT NULL,
                radius INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                predicted_rul_months REAL NOT NULL,
                near_poi TEXT,
                rainfall_mm REAL DEFAULT 0.0,
                annotated_image_url TEXT,
                ai_summary TEXT,
                segment_id TEXT,
                first_reported_at TEXT NOT NULL,
                last_updated_at TEXT NOT NULL,
                FOREIGN KEY(segment_id) REFERENCES road_segments(id)
            );

            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY,
                cluster_id TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                raw_image_path TEXT,
                annotated_image_url TEXT,
                detected_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_area_ratio REAL NOT NULL,
                rainfall_mm REAL NOT NULL,
                risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                notes TEXT,
                ai_description TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(cluster_id) REFERENCES hazard_clusters(id)
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id TEXT PRIMARY KEY,
                alert_type TEXT NOT NULL,
                recipient_department TEXT NOT NULL,
                status TEXT NOT NULL,
                cluster_ids_json TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                pdf_url TEXT,
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed initial Hazaribagh pilot segments and clusters if empty
        seg_count = cur.execute("SELECT COUNT(*) FROM road_segments").fetchone()[0]
        if seg_count == 0:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            segments = [
                (
                    "SEG-HZ-01",
                    "way/1029401",
                    "Main Road (Sadar Hospital Corridor)",
                    "primary",
                    json.dumps([[85.3602, 23.9945], [85.3642, 23.9961], [85.3688, 23.9978]]),
                    14500,
                    1240.0,
                    38.5,
                    2.1,
                    now,
                ),
                (
                    "SEG-HZ-02",
                    "way/1029402",
                    "Matwari - Korrah Link Road",
                    "secondary",
                    json.dumps([[85.3485, 23.9825], [85.3520, 23.9850], [85.3568, 23.9882]]),
                    9200,
                    1240.0,
                    47.2,
                    4.5,
                    now,
                ),
                (
                    "SEG-HZ-03",
                    "way/1029403",
                    "NH-33 Bypass Service Lane",
                    "primary",
                    json.dumps([[85.3720, 24.0090], [85.3780, 24.0120], [85.3845, 24.0155]]),
                    18000,
                    1240.0,
                    56.8,
                    8.3,
                    now,
                ),
                (
                    "SEG-HZ-04",
                    "way/1029404",
                    "Lake Road Residential Sector",
                    "residential",
                    json.dumps([[85.3410, 23.9755], [85.3450, 23.9780], [85.3492, 23.9802]]),
                    3100,
                    1240.0,
                    79.4,
                    18.0,
                    now,
                ),
            ]
            cur.executemany(
                """
                INSERT INTO road_segments (
                    id, osm_way_id, road_name, road_type, coordinates_json,
                    traffic_daily, annual_rainfall_mm, estimated_pci,
                    remaining_life_months, last_assessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                segments,
            )

        clus_count = cur.execute("SELECT COUNT(*) FROM hazard_clusters").fetchone()[0]
        if clus_count == 0:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            clusters = [
                (
                    "RS-HZ-01",
                    "Main Road (Near Sadar Hospital)",
                    23.9961,
                    85.3642,
                    "Severe",
                    "pothole",
                    4,
                    86.4,
                    "CRITICAL",
                    "#dc2626",
                    28,
                    "ACTIVE",
                    2.1,
                    "140m from Sadar Hospital",
                    18.4,
                    "/static/samples/sample-inference-01.png",
                    "Severe pothole cluster along primary hospital corridor posing acute ambulance and two-wheeler hazard during wet weather.",
                    "SEG-HZ-01",
                    now,
                    now,
                ),
                (
                    "RS-HZ-02",
                    "Matwari Chowk Junction",
                    23.9850,
                    85.3520,
                    "Severe",
                    "alligator_crack",
                    3,
                    78.9,
                    "CRITICAL",
                    "#dc2626",
                    24,
                    "ACTIVE",
                    4.5,
                    "210m from St. Xavier's School",
                    18.4,
                    None,
                    "Interconnected fatigue cracking with standing surface water causing rapid sub-base weakening.",
                    "SEG-HZ-02",
                    now,
                    now,
                ),
                (
                    "RS-HZ-03",
                    "NH-33 Bypass Service Lane",
                    24.0120,
                    85.3780,
                    "Moderate",
                    "pothole",
                    2,
                    64.2,
                    "HIGH",
                    "#f59e0b",
                    20,
                    "ACTIVE",
                    8.3,
                    "420m from Highway Trauma Center",
                    12.0,
                    None,
                    "Heavy commercial vehicle corridor showing edge ravelling and progressive pothole formation.",
                    "SEG-HZ-03",
                    now,
                    now,
                ),
                (
                    "RS-HZ-04",
                    "Lake Road Residential Sector",
                    23.9780,
                    85.3450,
                    "Minor",
                    "longitudinal_crack",
                    1,
                    38.5,
                    "MODERATE",
                    "#facc15",
                    14,
                    "ACTIVE",
                    18.0,
                    ">500m from major POIs",
                    6.2,
                    None,
                    "Early-stage surface crack suitable for preventive crack sealing before monsoon.",
                    "SEG-HZ-04",
                    now,
                    now,
                ),
            ]
            cur.executemany(
                """
                INSERT INTO hazard_clusters (
                    id, name, centroid_lat, centroid_lon, highest_severity, damage_type,
                    report_count, current_risk_score, risk_level, marker_color, radius,
                    status, predicted_rul_months, near_poi, rainfall_mm,
                    annotated_image_url, ai_summary, segment_id, first_reported_at, last_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                clusters,
            )


def find_nearest_segment(lat: float, lon: float) -> Optional[Dict[str, Any]]:
    """Find the closest pilot road segment by midpoint distance."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM road_segments").fetchall()
    best_seg = None
    best_dist = float("inf")
    for row in rows:
        coords = json.loads(row["coordinates_json"])
        for pt in coords:
            d = haversine_meters(lat, lon, pt[1], pt[0])
            if d < best_dist:
                best_dist = d
                best_seg = dict(row)
    return best_seg


def find_nearby_cluster(lat: float, lon: float, radius_m: float = 15.0) -> Optional[Dict[str, Any]]:
    """Return an active cluster within radius_m meters (DBSCAN-style deduplication)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM hazard_clusters WHERE status != 'REPAIRED'"
        ).fetchall()
    nearest = None
    min_dist = radius_m
    for row in rows:
        d = haversine_meters(lat, lon, row["centroid_lat"], row["centroid_lon"])
        if d <= min_dist:
            min_dist = d
            nearest = dict(row)
    return nearest


def upsert_report_and_cluster(
    lat: float,
    lon: float,
    raw_image_path: str,
    annotated_image_url: str,
    detected_class: str,
    confidence: float,
    bbox_area_ratio: float,
    rainfall_mm: float,
    base_score: float,
    severity_label: str,
    near_poi: str,
    road_name: str,
    notes: str,
    ai_description: str,
    rul_calculator,
) -> Tuple[str, Dict[str, Any], bool]:
    """Insert report, merge into existing 15m cluster or create new, and update segment PCI."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report_id = f"REP-{uuid.uuid4().hex[:8].upper()}"
    existing = find_nearby_cluster(lat, lon, radius_m=15.0)
    segment = find_nearest_segment(lat, lon)
    segment_id = segment["id"] if segment else None

    merged = False
    with get_conn() as conn:
        cur = conn.cursor()
        if existing:
            merged = True
            cluster_id = existing["id"]
            new_count = existing["report_count"] + 1
            # Update centroid running mean
            new_lat = round(
                (existing["centroid_lat"] * existing["report_count"] + lat) / new_count,
                6,
            )
            new_lon = round(
                (existing["centroid_lon"] * existing["report_count"] + lon) / new_count,
                6,
            )
            # Apply log2(1 + R_c) cluster multiplier capped at 100
            boosted_score = round(
                min(100.0, max(existing["current_risk_score"], base_score) * math.log2(1 + new_count) / math.log2(2 if new_count == 1 else new_count)),
                1,
            )
            # Ensure repeat reports always escalate score noticeably up to 100
            boosted_score = round(min(100.0, max(existing["current_risk_score"] + 4.5, base_score * (1 + 0.12 * math.log2(1 + new_count)))), 1)
        else:
            cluster_id = f"RS-{uuid.uuid4().hex[:6].upper()}"
            new_count = 1
            new_lat = round(lat, 6)
            new_lon = round(lon, 6)
            boosted_score = round(min(100.0, base_score), 1)

        if boosted_score >= 75.0:
            risk_level, marker_color, radius = "CRITICAL", "#dc2626", 28
        elif boosted_score >= 45.0:
            risk_level, marker_color, radius = "HIGH", "#f59e0b", 20
        else:
            risk_level, marker_color, radius = "MODERATE", "#facc15", 14

        # Compute segment PCI & RUL
        if segment:
            new_pci, new_rul = rul_calculator(
                segment["estimated_pci"],
                boosted_score,
                segment["traffic_daily"],
                segment["annual_rainfall_mm"],
            )
            cur.execute(
                """
                UPDATE road_segments
                SET estimated_pci = ?, remaining_life_months = ?, last_assessed_at = ?
                WHERE id = ?
                """,
                (new_pci, new_rul, now, segment_id),
            )
        else:
            new_rul = 2.4 if risk_level == "CRITICAL" else (6.8 if risk_level == "HIGH" else 16.5)

        if existing:
            cur.execute(
                """
                UPDATE hazard_clusters
                SET centroid_lat = ?, centroid_lon = ?, highest_severity = ?,
                    damage_type = ?, report_count = ?, current_risk_score = ?,
                    risk_level = ?, marker_color = ?, radius = ?,
                    predicted_rul_months = ?, near_poi = ?, rainfall_mm = ?,
                    annotated_image_url = ?, ai_summary = ?, last_updated_at = ?
                WHERE id = ?
                """,
                (
                    new_lat,
                    new_lon,
                    severity_label,
                    detected_class,
                    new_count,
                    boosted_score,
                    risk_level,
                    marker_color,
                    radius,
                    new_rul,
                    near_poi,
                    rainfall_mm,
                    annotated_image_url,
                    ai_description,
                    now,
                    cluster_id,
                ),
            )
        else:
            display_name = road_name or f"Reported Hazard ({new_lat:.4f}, {new_lon:.4f})"
            cur.execute(
                """
                INSERT INTO hazard_clusters (
                    id, name, centroid_lat, centroid_lon, highest_severity, damage_type,
                    report_count, current_risk_score, risk_level, marker_color, radius,
                    status, predicted_rul_months, near_poi, rainfall_mm,
                    annotated_image_url, ai_summary, segment_id, first_reported_at, last_updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cluster_id,
                    display_name,
                    new_lat,
                    new_lon,
                    severity_label,
                    detected_class,
                    new_count,
                    boosted_score,
                    risk_level,
                    marker_color,
                    radius,
                    new_rul,
                    near_poi,
                    rainfall_mm,
                    annotated_image_url,
                    ai_description,
                    segment_id,
                    now,
                    now,
                ),
            )

        cur.execute(
            """
            INSERT INTO reports (
                id, cluster_id, latitude, longitude, raw_image_path,
                annotated_image_url, detected_class, confidence, bbox_area_ratio,
                rainfall_mm, risk_score, risk_level, notes, ai_description, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                cluster_id,
                lat,
                lon,
                raw_image_path,
                annotated_image_url,
                detected_class,
                confidence,
                bbox_area_ratio,
                rainfall_mm,
                boosted_score,
                risk_level,
                notes,
                ai_description,
                now,
            ),
        )

        cluster_row = dict(
            cur.execute("SELECT * FROM hazard_clusters WHERE id = ?", (cluster_id,)).fetchone()
        )
    return report_id, cluster_row, merged


def list_clusters(status_filter: Optional[str] = None, min_risk: float = 0.0) -> List[Dict[str, Any]]:
    """Return hazard clusters sorted by highest risk score."""
    query = "SELECT * FROM hazard_clusters WHERE current_risk_score >= ?"
    params: List[Any] = [min_risk]
    if status_filter and status_filter != "ALL":
        query += " AND status = ?"
        params.append(status_filter)
    query += " ORDER BY current_risk_score DESC, last_updated_at DESC"
    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def update_cluster_status(cluster_id: str, new_status: str) -> Optional[Dict[str, Any]]:
    """Update repair workflow status for a hazard cluster."""
    allowed = {"ACTIVE", "VERIFIED", "WORK_IN_PROGRESS", "REPAIRED"}
    if new_status not in allowed:
        raise ValueError(f"Status must be one of {allowed}")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE hazard_clusters SET status = ?, last_updated_at = ? WHERE id = ?",
            (new_status, now, cluster_id),
        )
        row = cur.execute("SELECT * FROM hazard_clusters WHERE id = ?", (cluster_id,)).fetchone()
    return dict(row) if row else None


def list_road_segments() -> List[Dict[str, Any]]:
    """Return all monitored road segments with PCI and RUL."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM road_segments ORDER BY remaining_life_months ASC").fetchall()
    return [dict(r) for r in rows]


def log_alert(
    alert_type: str,
    recipient_department: str,
    status: str,
    cluster_ids: List[str],
    summary_text: str,
    pdf_url: Optional[str],
) -> Dict[str, Any]:
    """Persist an authority alert dispatch record."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO alerts (
                id, alert_type, recipient_department, status,
                cluster_ids_json, summary_text, pdf_url, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert_id,
                alert_type,
                recipient_department,
                status,
                json.dumps(cluster_ids),
                summary_text,
                pdf_url,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    return dict(row)


def list_alerts() -> List[Dict[str, Any]]:
    """Return recent authority alerts."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM alerts ORDER BY created_at DESC LIMIT 20").fetchall()
    return [dict(r) for r in rows]
