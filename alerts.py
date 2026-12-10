"""Work-order PDF digest generation and optional SMTP email dispatch."""

import os
import smtplib
import time
import uuid
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
WORK_ORDERS_DIR = BASE_DIR / "static" / "work_orders"
WORK_ORDERS_DIR.mkdir(parents=True, exist_ok=True)


def generate_pdf_work_order(clusters: List[Dict[str, Any]], department: str) -> Dict[str, Any]:
    """Compile prioritized Red Zones into a formatted PDF work order using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    filename = f"RoadSense_WorkOrder_{ts_tag}_{uuid.uuid4().hex[:4]}.pdf"
    pdf_path = WORK_ORDERS_DIR / filename

    fig = Figure(figsize=(8.27, 11.69))  # A4 portrait
    ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
    ax.axis("off")

    lines = [
        ("ROADSENSE AI — PRIORITY ROAD MAINTENANCE WORK ORDER", 14, "bold", "#0f172a"),
        (f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Target Dept: {department}", 9, "normal", "#475569"),
        ("-" * 92, 9, "normal", "#cbd5e1"),
        ("", 8, "normal", "#000000"),
    ]

    for idx, c in enumerate(clusters[:8], 1):
        lines.append((
            f"{idx}. [{c['risk_level']} | Score: {c['current_risk_score']}/100] {c['name']}",
            10,
            "bold",
            "#b91c1c" if c["risk_level"] == "CRITICAL" else "#92400e",
        ))
        lines.append((
            f"   ID: {c['id']} | Type: {c['damage_type']} | Reports: {c['report_count']} | RUL: {c['predicted_rul_months']} mos",
            8.5,
            "normal",
            "#1e293b",
        ))
        lines.append((
            f"   GPS: {c['centroid_lat']}, {c['centroid_lon']} | Context: {c.get('near_poi', 'N/A')} | Rain: {c.get('rainfall_mm', 0)} mm",
            8.5,
            "normal",
            "#334155",
        ))
        summary = (c.get("ai_summary") or "")[:105]
        if summary:
            lines.append((f"   Note: {summary}", 8, "italic", "#475569"))
        lines.append(("", 6, "normal", "#000000"))

    y = 0.97
    for text, size, weight, color in lines:
        if text:
            style = "italic" if weight == "italic" else "normal"
            fw = "bold" if weight == "bold" else "normal"
            ax.text(0.0, y, text, fontsize=size, fontweight=fw, fontstyle=style, color=color, va="top", transform=ax.transAxes)
        y -= 0.025 if size <= 9 else 0.032
        if y < 0.05:
            break

    with PdfPages(str(pdf_path)) as pdf:
        pdf.savefig(fig)

    summary_lines = [
        f"RoadSense AI Work-Order Digest ({len(clusters)} priority zones) for {department}:",
        *[
            f"- {c['id']} [{c['risk_level']} {c['current_risk_score']}] {c['name']} ({c['centroid_lat']}, {c['centroid_lon']})"
            for c in clusters[:5]
        ],
    ]
    summary_text = "\n".join(summary_lines)

    # Attempt SMTP email if credentials are configured in environment
    email_status = "GENERATED_PDF"
    smtp_host = os.getenv("SMTP_HOST")
    smtp_user = os.getenv("SMTP_USER")
    smtp_pass = os.getenv("SMTP_PASS")
    recipient = os.getenv("ALERT_RECIPIENT")
    if smtp_host and smtp_user and smtp_pass and recipient:
        try:
            msg = EmailMessage()
            msg["Subject"] = f"[RoadSense AI] Priority Road Maintenance Work Order ({len(clusters)} Zones)"
            msg["From"] = smtp_user
            msg["To"] = recipient
            msg.set_content(summary_text)
            with open(pdf_path, "rb") as f:
                msg.add_attachment(f.read(), maintype="application", subtype="pdf", filename=filename)
            with smtplib.SMTP_SSL(smtp_host, int(os.getenv("SMTP_PORT", "465")), timeout=5) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            email_status = "SENT_EMAIL_AND_PDF"
        except Exception:
            email_status = "GENERATED_PDF_SMTP_FAILED"

    return {
        "filename": filename,
        "pdf_url": f"/static/work_orders/{filename}",
        "status": email_status,
        "summary_text": summary_text,
    }
