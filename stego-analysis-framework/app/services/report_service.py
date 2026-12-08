"""Forensic report generation in JSON and standalone HTML formats."""
import os
import json
import time
from datetime import datetime
from typing import Dict, Any


class ReportService:
    def __init__(self, reports_dir: str = "results/reports"):
        self.reports_dir = reports_dir
        os.makedirs(self.reports_dir, exist_ok=True)

    def generate_report(
        self,
        image_info: Dict[str, Any],
        metadata: Dict[str, Any],
        traditional: Dict[str, Any],
        cnn: Dict[str, Any],
        fusion: Dict[str, Any],
        extraction: Dict[str, Any],
        bitplanes: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Synthesizes complete forensic case report in JSON and standalone HTML format.
        """
        timestamp_str = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        case_id = f"CASE-{int(time.time())}-{image_info.get('sha256', '')[:6].upper()}"

        report_data = {
            "case_id": case_id,
            "timestamp_utc": timestamp_str,
            "framework_version": "1.0.0",
            "image": image_info,
            "metadata": metadata,
            "classification_summary": {
                "verdict": fusion.get("classification"),
                "confidence": fusion.get("confidence_percentage"),
                "technique": fusion.get("technique"),
                "technique_confidence": fusion.get("technique_confidence"),
                "cnn_stego_probability": cnn.get("stego_probability"),
                "traditional_evidence_score": fusion.get("final_fusion_score"),
                "extraction_status": extraction.get("status"),
            },
            "traditional_analysis": traditional,
            "cnn_analysis": cnn,
            "fusion": fusion,
            "extraction": extraction,
            "bitplanes": {
                "analyzed_count": bitplanes.get("analyzed_planes_count", 0),
                "suspicious_patterns": bitplanes.get("suspicious_patterns", []),
            },
            "limitations_and_disclaimer": (
                "1. Traditional statistical indicators (Chi-Square, LSB distribution) evaluate empirical deviations from expected spatial continuity and may be influenced by complex textures or compression. "
                "2. CNN classifications reflect probabilistic patterns learned from training distributions and require contextual corroboration. "
                "3. Payload extraction is limited to supported plaintext/signature formats. Inability to extract does not disprove steganographic presence if cryptographic encryption or proprietary keying was used."
            ),
        }

        # 1. Save JSON Report
        json_filename = f"report_{case_id}.json"
        json_path = os.path.join(self.reports_dir, json_filename)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        # 2. Build and save HTML Report
        html_filename = f"report_{case_id}.html"
        html_path = os.path.join(self.reports_dir, html_filename)
        html_content = self._render_html_report(report_data)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return {
            "case_id": case_id,
            "timestamp": timestamp_str,
            "json_path": json_path,
            "json_url": f"/results/reports/{json_filename}",
            "html_path": html_path,
            "html_url": f"/results/reports/{html_filename}",
            "data": report_data,
        }

    def _render_html_report(self, data: Dict[str, Any]) -> str:
        case_id = data["case_id"]
        ts = data["timestamp_utc"]
        img = data["image"]
        summary = data["classification_summary"]
        trad = data["traditional_analysis"]
        cnn = data["cnn_analysis"]
        ext = data["extraction"]

        verdict_color = "#10b981" if summary["verdict"] == "COVER" else ("#ef4444" if summary["verdict"] == "LIKELY STEGO" else "#f59e0b")

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Forensic Steganalysis Report - {case_id}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #0f172a; color: #f8fafc; padding: 2rem; margin: 0; line-height: 1.5; }}
        .container {{ max-width: 960px; margin: 0 auto; background: #1e293b; border-radius: 12px; padding: 2.5rem; border: 1px solid #334155; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }}
        h1, h2, h3 {{ color: #38bdf8; margin-top: 0; }}
        .header {{ border-bottom: 2px solid #334155; padding-bottom: 1.5rem; margin-bottom: 2rem; display: flex; justify-content: space-between; align-items: center; }}
        .badge {{ display: inline-block; padding: 0.35rem 0.85rem; border-radius: 9999px; font-weight: 700; font-size: 0.875rem; text-transform: uppercase; }}
        .verdict-box {{ background: #0f172a; border-left: 6px solid {verdict_color}; padding: 1.5rem; border-radius: 6px; margin-bottom: 2rem; }}
        table {{ width: 100%; border-collapse: collapse; margin-bottom: 1.5rem; }}
        th, td {{ text-align: left; padding: 0.75rem; border-bottom: 1px solid #334155; font-size: 0.9rem; }}
        th {{ background: #0f172a; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }}
        code {{ background: #0f172a; padding: 0.2rem 0.4rem; border-radius: 4px; font-family: monospace; color: #38bdf8; font-size: 0.85rem; }}
        .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 1.5rem; margin-bottom: 2rem; }}
        .card {{ background: #0f172a; padding: 1.25rem; border-radius: 8px; border: 1px solid #334155; }}
        .footer {{ font-size: 0.8rem; color: #64748b; border-top: 1px solid #334155; padding-top: 1.5rem; margin-top: 2.5rem; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1>Forensic Steganalysis Report</h1>
                <p style="color: #94a3b8; margin: 0;">Case Identification: <code>{case_id}</code></p>
                <p style="color: #94a3b8; margin: 0;">Generated: {ts}</p>
            </div>
            <div>
                <span class="badge" style="background: {verdict_color}22; color: {verdict_color}; border: 1px solid {verdict_color};">{summary["verdict"]}</span>
            </div>
        </div>

        <div class="verdict-box">
            <h2 style="color: {verdict_color}; margin-bottom: 0.5rem;">Verdict: {summary["verdict"]} ({summary["confidence"]}%)</h2>
            <p style="margin: 0; color: #cbd5e1;"><strong>Identified Technique:</strong> {summary["technique"]} (Confidence: {summary["technique_confidence"]}%)</p>
            <p style="margin: 0.25rem 0 0; color: #cbd5e1;"><strong>Extraction Status:</strong> {summary["extraction_status"]}</p>
        </div>

        <h3>1. Evidence Specimen Information</h3>
        <table>
            <tr><th>Property</th><th>Value</th><th>Property</th><th>Value</th></tr>
            <tr><td>Filename</td><td>{img.get("filename")}</td><td>Format</td><td>{img.get("format")}</td></tr>
            <tr><td>Dimensions</td><td>{img.get("dimensions")}</td><td>Channels</td><td>{img.get("channels")} ({img.get("color_mode")})</td></tr>
            <tr><td>File Size</td><td>{img.get("size_formatted")}</td><td>SHA-256</td><td><code>{img.get("sha256")}</code></td></tr>
        </table>

        <h3>2. Detection Evidence Breakdown</h3>
        <div class="grid">
            <div class="card">
                <h4 style="color: #38bdf8; margin-top:0;">Traditional Statistical Forensics</h4>
                <p><strong>Evidence Score:</strong> {data["fusion"].get("final_fusion_score")} (Normalized)</p>
                <p><strong>Chi-Square Indication:</strong> {trad.get("chi_square", {}).get("average_indication_score")}</p>
                <p><strong>LSB Entropy:</strong> {trad.get("entropy", {}).get("average_lsb_entropy")} bits</p>
                <p><strong>Pixel Correlation:</strong> {trad.get("pixel_correlation", {}).get("overall_correlation")}</p>
            </div>
            <div class="card">
                <h4 style="color: #38bdf8; margin-top:0;">Deep Learning Residual Classifier</h4>
                <p><strong>Model Engine:</strong> {cnn.get("model_engine", "PyTorch StegoNet")}</p>
                <p><strong>Stego Posterior:</strong> {(cnn.get("stego_probability", 0)*100):.2f}%</p>
                <p><strong>Cover Posterior:</strong> {(cnn.get("cover_probability", 0)*100):.2f}%</p>
                <p><strong>Predicted Technique:</strong> {cnn.get("technique")} ({(cnn.get("technique_probability", 0)*100):.1f}%)</p>
            </div>
        </div>

        <h3>3. Hidden Data Extraction Findings</h3>
        <div class="card" style="margin-bottom: 2rem;">
            <p><strong>Status:</strong> {ext.get("status")}</p>
            <p><strong>Recovered Type:</strong> {ext.get("recovered_type") or "None"}</p>
            {"<p><strong>Recovered Text:</strong> <code style='display:block; padding: 1rem; margin-top: 0.5rem; word-break: break-all;'>" + (ext.get("recovered_text") or "") + "</code></p>" if ext.get("recovered_text") else ""}
            {"<p><strong>File Payload:</strong> " + str(ext.get("file_info", {}).get("name")) + " (" + str(ext.get("file_info", {}).get("size_bytes")) + " bytes) - SHA-256: <code>" + str(ext.get("sha256")) + "</code></p>" if ext.get("file_info") else ""}
            <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 0.5rem;">{ext.get("interpretation") or ext.get("message") or ""}</p>
        </div>

        <h3>4. Forensic Limitations & Scientific Notes</h3>
        <p style="font-size: 0.85rem; color: #94a3b8;">{data["limitations_and_disclaimer"]}</p>

        <div class="footer">
            Hybrid Image Steganalysis and Hidden Data Extraction Framework | Scientific Research Platform
        </div>
    </div>
</body>
</html>
"""
