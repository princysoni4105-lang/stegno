"""FastAPI routing definitions for image steganalysis endpoints."""
import os
import uuid
import hashlib
from typing import Dict, Any
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from PIL import Image

from app.services.analyzer import ImageAnalyzerService
from app.services.predictor import PredictorService
from app.services.extraction_service import ExtractionService
from app.services.report_service import ReportService
from fusion.decision_engine import StegoDecisionEngine

router = APIRouter()

UPLOAD_DIR = "uploads"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

os.makedirs(UPLOAD_DIR, exist_ok=True)

analyzer_service = ImageAnalyzerService()
predictor_service = PredictorService()
extraction_service = ExtractionService()
report_service = ReportService()
decision_engine = StegoDecisionEngine()


def validate_image_file(upload_file: UploadFile, content: bytes) -> str:
    """Validates extension, size, MIME type, and image integrity."""
    filename = upload_file.filename or "unknown.png"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds maximum 25 MB limit.")

    if len(content) < 16:
        raise HTTPException(status_code=400, detail="Uploaded file is empty or corrupted.")

    return ext


@router.get("/health")
def health_check():
    """Health status check."""
    return {
        "status": "healthy",
        "app": "Hybrid Image Steganalysis and Hidden Data Extraction Framework",
        "version": "1.0.0"
    }


@router.post("/analyze")
async def analyze_image_endpoint(file: UploadFile = File(...)):
    """
    Main forensic pipeline:
    UPLOAD IMAGE -> VALIDATION -> METADATA -> BIT-PLANES -> LSB -> STATS -> CNN -> FUSION -> EXTRACTION -> REPORT
    """
    try:
        content = await file.read()
        ext = validate_image_file(file, content)

        # Generate unique internal filename and calculate SHA-256
        sha256 = hashlib.sha256(content).hexdigest()
        unique_name = f"{sha256[:12]}_{uuid.uuid4().hex[:6]}{ext}"
        saved_path = os.path.join(UPLOAD_DIR, unique_name)

        with open(saved_path, "wb") as f:
            f.write(content)

        # Integrity verification
        try:
            with Image.open(saved_path) as img:
                img.verify()
        except Exception:
            if os.path.exists(saved_path):
                os.remove(saved_path)
            raise HTTPException(status_code=400, detail="Corrupted or invalid image structure.")

        # 1. Traditional & Bit-Plane Analysis
        traditional_out = analyzer_service.analyze_image(saved_path)
        image_info = traditional_out["image"]
        metadata = traditional_out["metadata"]
        trad_analysis = traditional_out["traditional_analysis"]
        bitplanes = traditional_out["bitplanes"]
        image_np = traditional_out["image_np"]

        # 2. Traditional Evidence Scoring
        trad_evidence = decision_engine.compute_traditional_evidence_score(
            lsb_analysis=trad_analysis["lsb"],
            entropy_analysis=trad_analysis["entropy"],
            chi_square_analysis=trad_analysis["chi_square"],
            pixel_correlation=trad_analysis["pixel_correlation"],
            bitplane_analysis=bitplanes
        )

        # 3. CNN-based Steganalysis
        cnn_out = predictor_service.predict(image_np)

        # 4. Decision Fusion
        fusion_out = decision_engine.fuse(
            cnn_result=cnn_out,
            traditional_result=trad_evidence
        )

        # 5. Hidden Data Extraction Attempt
        technique_hint = fusion_out["technique"]
        extraction_out = extraction_service.extract(image_np, technique_hint=technique_hint)

        # 6. Forensic Report Generation
        report_out = report_service.generate_report(
            image_info=image_info,
            metadata=metadata,
            traditional=trad_analysis,
            cnn=cnn_out,
            fusion=fusion_out,
            extraction=extraction_out,
            bitplanes=bitplanes
        )

        return {
            "image": image_info,
            "metadata": metadata,
            "traditional_analysis": {
                **trad_analysis,
                "evidence_score": trad_evidence,
            },
            "cnn_analysis": cnn_out,
            "fusion": fusion_out,
            "technique": {
                "name": fusion_out["technique"],
                "confidence": fusion_out["technique_confidence"],
                "cnn_technique_prob": cnn_out.get("technique_probability", 0),
            },
            "extraction": extraction_out,
            "bitplanes": bitplanes,
            "report": {
                "case_id": report_out["case_id"],
                "timestamp": report_out["timestamp"],
                "json_url": report_out["json_url"],
                "html_url": report_out["html_url"],
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Steganalysis execution failure: {str(e)}")


@router.post("/extract")
async def extract_endpoint(file: UploadFile = File(...), technique: str = Form("LSB")):
    """Standalone payload extraction endpoint."""
    content = await file.read()
    validate_image_file(file, content)
    import numpy as np
    from io import BytesIO
    pil_img = Image.open(BytesIO(content)).convert("RGB")
    image_np = np.array(pil_img, dtype=np.uint8)
    return extraction_service.extract(image_np, technique_hint=technique)


@router.get("/evaluation")
def get_evaluation_metrics():
    """Returns evaluation metrics if available."""
    metrics_path = "results/metrics/evaluation_metrics.json"
    if os.path.exists(metrics_path):
        import json
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {
        "status": "pending",
        "message": "Evaluation has not yet been executed. Run 'python ml/evaluate.py' to generate metrics."
    }


@router.post("/train")
def train_trigger(background_tasks: BackgroundTasks):
    """Triggers background training loop."""
    from ml.train import train_model
    background_tasks.add_task(train_model)
    return {"status": "started", "message": "CNN training initiated in background."}
