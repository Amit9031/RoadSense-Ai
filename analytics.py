"""Context-aware risk scoring, Overpass/Open-Meteo clients, PCI/RUL model, and LLM assistant."""

import datetime
import json
import math
import os
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

# In-memory 1-hour TTL caches to avoid redundant API hits
_WEATHER_CACHE: Dict[Tuple[float, float], Tuple[float, float]] = {}
_OSM_CACHE: Dict[Tuple[float, float], Tuple[float, Dict[str, Any]]] = {}
CACHE_TTL_SEC = 3600.0


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def fetch_open_meteo_rainfall(lat: float, lng: float) -> float:
    """Fetch 24-hour cumulative rainfall from Open-Meteo API with 1-hour cache."""
    import time

    key = (round(lat, 3), round(lng, 3))
    now = time.time()
    if key in _WEATHER_CACHE:
        ts, val = _WEATHER_CACHE[key]
        if now - ts < CACHE_TTL_SEC:
            return val

    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lng}&daily=precipitation_sum&timezone=auto"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "RoadSense-AI/1.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            daily_precip = data.get("daily", {}).get("precipitation_sum", [0.0])
            rain_mm = float(daily_precip[0]) if daily_precip and daily_precip[0] is not None else 0.0
            _WEATHER_CACHE[key] = (now, rain_mm)
            return rain_mm
    except Exception:
        return 18.4  # Pilot monsoon fallback


def fetch_osm_context(lat: float, lng: float) -> Dict[str, Any]:
    """Query Overpass API for nearby hospitals/schools and road hierarchy."""
    import time

    key = (round(lat, 3), round(lng, 3))
    now = time.time()
    if key in _OSM_CACHE:
        ts, val = _OSM_CACHE[key]
        if now - ts < CACHE_TTL_SEC:
            return val

    fallback = {
        "road_name": f"Hazaribagh Sector Road ({lat:.4f}, {lng:.4f})",
        "road_type": "secondary",
        "nearest_poi": "180m from Sadar Hospital & School Zone",
        "nearest_poi_meters": 180.0,
        "source": "pilot_fallback",
    }

    overpass_ql = f"""
    [out:json][timeout:4];
    (
      node["amenity"~"hospital|clinic|school|college"](around:500,{lat},{lng});
      way["amenity"~"hospital|clinic|school|college"](around:500,{lat},{lng});
      way["highway"](around:80,{lat},{lng});
    );
    out center 15;
    """
    try:
        body = urllib.parse.urlencode({"data": overpass_ql}).encode("utf-8")
        req = urllib.request.Request(
            "https://overpass-api.de/api/interpreter",
            data=body,
            headers={"User-Agent": "RoadSense-AI/1.0"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        road_name = None
        road_type = "secondary"
        best_poi_name = None
        best_poi_dist = 9999.0

        for el in payload.get("elements", []):
            tags = el.get("tags", {})
            if "highway" in tags and not road_name:
                road_type = tags.get("highway", "secondary")
                road_name = tags.get("name") or f"{road_type.title()} Road"
            if tags.get("amenity") in {"hospital", "clinic", "school", "college"}:
                elat = el.get("lat") or el.get("center", {}).get("lat")
                elon = el.get("lon") or el.get("center", {}).get("lon")
                if elat is not None and elon is not None:
                    d = _haversine_m(lat, lng, float(elat), float(elon))
                    if d < best_poi_dist:
                        best_poi_dist = d
                        poi_label = tags.get("name") or tags["amenity"].title()
                        best_poi_name = f"{int(round(d))}m from {poi_label}"

        result = {
            "road_name": road_name or fallback["road_name"],
            "road_type": road_type,
            "nearest_poi": best_poi_name or "No schools/hospitals within 500m",
            "nearest_poi_meters": best_poi_dist if best_poi_name else 800.0,
            "source": "overpass_live",
        }
        _OSM_CACHE[key] = (now, result)
        return result
    except Exception:
        _OSM_CACHE[key] = (now, fallback)
        return fallback


def compute_traffic_factor(road_type: str, hour_local: Optional[int] = None) -> Tuple[float, str]:
    """Compute traffic factor Tf in [1, 5] using road functional class and diurnal peak hours."""
    if hour_local is None:
        hour_local = datetime.datetime.now().hour
    is_peak = (8 <= hour_local <= 11) or (17 <= hour_local <= 21)

    rt = (road_type or "secondary").lower()
    if rt in {"trunk", "primary", "motorway"}:
        tf = 5.0 if is_peak else 4.0
        desc = f"Primary Corridor ({'Peak' if is_peak else 'Off-Peak'} Flow)"
    elif rt in {"secondary", "tertiary"}:
        tf = 4.0 if is_peak else 3.0
        desc = f"Collector Road ({'Peak' if is_peak else 'Off-Peak'} Flow)"
    else:
        tf = 2.5 if is_peak else 1.5
        desc = f"Residential Street ({'Peak' if is_peak else 'Off-Peak'} Flow)"
    return tf, desc


def compute_risk_score(
    confidence: float,
    area_ratio: float,
    rainfall_mm: float,
    traffic_factor: float,
    poi_meters: float,
) -> Dict[str, Any]:
    """Compute Context-Aware Road Severity Index (RSI) in [0, 100]."""
    # Intrinsic damage severity Ds in [1, 10]
    ds = min(10.0, max(2.0, (confidence * 6.0) + (area_ratio * 42.0)))

    # Rainfall factor Rf in [1, 5]
    if rainfall_mm > 30.0:
        rf = 5.0
    elif rainfall_mm > 10.0:
        rf = 3.5
    elif rainfall_mm > 1.0:
        rf = 2.0
    else:
        rf = 1.0

    # Proximity factor Pf in [1, 5]
    if poi_meters <= 200.0:
        pf = 5.0
    elif poi_meters <= 500.0:
        pf = 3.0
    else:
        pf = 1.0

    # Normalize weighted sum onto [0, 100]
    # Max weighted sum: 0.40*10 + 0.25*5 + 0.20*5 + 0.15*5 = 4.0 + 1.25 + 1.0 + 0.75 = 7.0
    weighted = 0.40 * ds + 0.25 * traffic_factor + 0.20 * rf + 0.15 * pf
    score = round(min(100.0, max(15.0, (weighted / 7.0) * 100.0)), 1)

    if score >= 75.0:
        level, color, sla = "CRITICAL", "#dc2626", "< 48 hours"
    elif score >= 45.0:
        level, color, sla = "HIGH", "#f59e0b", "< 7 days"
    else:
        level, color, sla = "MODERATE", "#facc15", "Routine cyclical maintenance"

    severity_label = "Severe" if area_ratio >= 0.08 or score >= 75 else ("Moderate" if score >= 45 else "Minor")

    return {
        "score": score,
        "level": level,
        "color": color,
        "sla": sla,
        "severity_label": severity_label,
        "factors": {
            "damage_severity_ds": round(ds, 2),
            "traffic_factor_tf": round(traffic_factor, 2),
            "rainfall_factor_rf": round(rf, 2),
            "proximity_factor_pf": round(pf, 2),
        },
    }


def compute_pci_and_rul(
    current_pci: float,
    hazard_score: float,
    traffic_daily: int,
    annual_rainfall_mm: float,
) -> Tuple[float, float]:
    """Estimate updated Pavement Condition Index (PCI) and Remaining Useful Life (months)."""
    alpha = 0.12
    beta = 0.18
    stress_multiplier = 1.0 + alpha * (traffic_daily / 1000.0) + beta * (annual_rainfall_mm / 1000.0)
    deduct = (hazard_score / 100.0) * 6.5 * stress_multiplier
    new_pci = round(max(10.0, min(100.0, current_pci - deduct)), 1)

    pci_failure = 25.0
    monthly_decay_rate = max(0.8, 1.15 * stress_multiplier)
    rul_months = round(max(0.5, (new_pci - pci_failure) / monthly_decay_rate), 1)
    return new_pci, rul_months


def _call_external_llm(prompt: str) -> Optional[str]:
    """Use Gemini or OpenAI API if configured in environment; otherwise return None."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={gemini_key}"
            )
            payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            pass

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            payload = json.dumps(
                {
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 250,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {openai_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            pass
    return None


def generate_hazard_narrative(
    damage_class: str,
    confidence: float,
    risk_score: float,
    risk_level: str,
    rainfall_mm: float,
    road_name: str,
    poi_text: str,
    rul_months: float,
    notes: str = "",
) -> Dict[str, str]:
    """Generate human-readable hazard description, commuter advisory, and PWD complaint draft."""
    prompt = (
        f"You are RoadSense AI civic assistant. Summarize this road hazard in 3 short labeled sections "
        f"(Description, Safety Advisory, PWD Complaint): class={damage_class}, confidence={confidence:.0%}, "
        f"risk_score={risk_score}/100 ({risk_level}), rain_24h={rainfall_mm}mm, road={road_name}, "
        f"nearby={poi_text}, remaining_life={rul_months} months, citizen_notes={notes}."
    )
    llm_raw = _call_external_llm(prompt)

    nice_cls = damage_class.replace("_", " ").title()
    description = (
        f"Detected {nice_cls} ({confidence:.0%} confidence) on {road_name}. "
        f"Combined with {rainfall_mm:.1f} mm 24-hour rainfall and location context ({poi_text}), "
        f"this hazard scores {risk_score}/100 ({risk_level} Zone) with an estimated pavement life of {rul_months} months."
    )
    if notes:
        description += f" Citizen note: \"{notes}\""

    if risk_level == "CRITICAL":
        advisory = (
            "ALERT: High risk of axle damage, sudden braking, and two-wheeler skidding—especially after rainfall. "
            "Reduce speed below 20 km/h and avoid the affected lane."
        )
    elif risk_level == "HIGH":
        advisory = (
            "CAUTION: Moderate-to-high surface distress detected. Maintain safe following distance and watch for standing water."
        )
    else:
        advisory = "ADVISORY: Minor pavement wear recorded. Safe to pass with normal caution."

    complaint_draft = (
        f"To: Executive Engineer, Public Works Department (PWD) / Municipal Corporation\n"
        f"Subject: [{risk_level} PRIORITY] Immediate Road Repair Request — {road_name}\n\n"
        f"Respected Sir/Madam,\n"
        f"RoadSense AI has logged a {risk_level}-grade {nice_cls} hazard on {road_name} ({poi_text}). "
        f"Context-aware Risk Index: {risk_score}/100 (24h rainfall: {rainfall_mm:.1f} mm; predicted RUL: {rul_months} months). "
        f"Kindly schedule inspection and cold-mix/hot-mix patching within the recommended SLA."
    )

    return {
        "engine": "external_llm" if llm_raw else "roadsense_nlp_template",
        "llm_response": llm_raw or "",
        "description": description,
        "safety_advisory": advisory,
        "complaint_draft": complaint_draft,
    }


def answer_assistant_query(
    question: str,
    clusters: list,
    road_segments: list,
) -> Dict[str, str]:
    """Answer citizen or engineer questions about active hazards, safety, and priority repairs."""
    q = (question or "").strip()
    critical = [c for c in clusters if c["risk_level"] == "CRITICAL" and c["status"] != "REPAIRED"]
    lowest_rul = road_segments[0] if road_segments else None

    context_summary = (
        f"Active clusters: {len(clusters)}, Critical red zones: {len(critical)}. "
        + (f"Top critical zone: {critical[0]['name']} (Score {critical[0]['current_risk_score']}). " if critical else "")
        + (f"Lowest road life: {lowest_rul['road_name']} ({lowest_rul['remaining_life_months']} months RUL)." if lowest_rul else "")
    )
    llm_ans = _call_external_llm(f"Context: {context_summary}\nUser question: {q}\nAnswer concisely:")
    if llm_ans:
        return {"engine": "external_llm", "answer": llm_ans}

    ql = q.lower()
    if "critical" in ql or "priority" in ql or "worst" in ql or "repair" in ql:
        if critical:
            top_list = "; ".join(f"{c['name']} (Score {c['current_risk_score']})" for c in critical[:3])
            ans = f"There are currently {len(critical)} CRITICAL Red Zones requiring <48h repair: {top_list}."
        else:
            ans = "There are currently no active CRITICAL Red Zones."
    elif "life" in ql or "rul" in ql or "pci" in ql or "deteriorat" in ql:
        if lowest_rul:
            ans = (
                f"The most deteriorated segment is {lowest_rul['road_name']} "
                f"(PCI: {lowest_rul['estimated_pci']}/100, Predicted Remaining Useful Life: {lowest_rul['remaining_life_months']} months)."
            )
        else:
            ans = "No road segment RUL metrics are recorded yet."
    elif "rain" in ql or "weather" in ql:
        ans = (
            "RoadSense AI fetches live 24-hour precipitation from Open-Meteo and assigns 20% weight to rainfall in the Risk Severity Index "
            "because water ingress accelerates pothole scouring and hydroplaning."
        )
    else:
        ans = f"RoadSense AI Overview: {context_summary} Ask about critical red zones, road remaining life (PCI/RUL), or rainfall risk."
    return {"engine": "roadsense_assistant", "answer": ans}
