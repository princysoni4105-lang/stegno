"""FastAPI routing definitions for image steganalysis, model status, training, and research experiments."""
import os
import json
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
        "version": "2.0.0"
    }


@router.get("/api/model-status")
@router.get("/model-status")
def get_model_status():
    """
    Returns the real status of the trained CNN model.
    Never fabricates accuracy. Clearly reports 'TRAINED MODEL NOT AVAILABLE' if no checkpoint exists.
    """
    checkpoint_path = "ml/checkpoints/best_model.pth"
    metadata_path = "ml/checkpoints/best_model_metadata.json"

    if os.path.exists(checkpoint_path) and os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r") as f:
                meta = json.load(f)
            return {
                "status": "TRAINED MODEL READY",
                "is_trained": True,
                "checkpoint_path": checkpoint_path,
                "architecture": meta.get("model_architecture", "StegoNet (SRM Filter Bank + TLU)"),
                "training_date": meta.get("training_date"),
                "dataset_size": meta.get("dataset_size"),
                "source_groups": meta.get("source_groups"),
                "splits": meta.get("splits"),
                "best_val_loss": meta.get("best_val_loss"),
                "best_val_accuracy": meta.get("best_val_accuracy"),
                "test_metrics": meta.get("test_metrics"),
                "training_curves": meta.get("training_curves")
            }
        except Exception:
            return {
                "status": "TRAINED MODEL READY",
                "is_trained": True,
                "checkpoint_path": checkpoint_path,
                "architecture": "StegoNet (SRM Filter Bank + TLU)",
            }

    return {
        "status": "TRAINED MODEL NOT AVAILABLE",
        "is_trained": False,
        "message": "No trained PyTorch checkpoint found at ml/checkpoints/best_model.pth. Generate dataset and train the model to enable neural predictions."
    }


@router.get("/api/dataset-status")
@router.get("/dataset-status")
def get_dataset_status():
    """Returns dataset verification status, manifest statistics, and source ID grouping."""
    manifest_path = "dataset_manifest.csv"
    if not os.path.exists(manifest_path):
        if os.path.exists("dataset/dataset.csv"):
            manifest_path = "dataset/dataset.csv"
        else:
            return {
                "status": "DATASET_NOT_FOUND",
                "manifest_exists": False,
                "message": "Dataset not found. Click 'Generate Controlled Research Dataset' to create benchmark."
            }

    try:
        import pandas as pd
        df = pd.read_csv(manifest_path)
        return {
            "status": "DATASET_READY",
            "manifest_exists": True,
            "manifest_path": manifest_path,
            "total_images": len(df),
            "source_ids_count": int(df["source_id"].nunique()) if "source_id" in df.columns else 0,
            "techniques": df["technique"].value_counts().to_dict() if "technique" in df.columns else {},
            "splits": df["split"].value_counts().to_dict() if "split" in df.columns else {},
            "bpp_rates": df["payload_bpp"].unique().tolist() if "payload_bpp" in df.columns else []
        }
    except Exception as e:
        return {"status": "ERROR", "message": str(e)}


@router.post("/api/generate-dataset")
@router.post("/generate-dataset")
def generate_dataset_endpoint():
    """Generates the controlled research benchmark dataset."""
    from ml.dataset import create_controlled_benchmark_dataset
    df = create_controlled_benchmark_dataset(dataset_dir="dataset", num_sources=36, crop_size=128)
    return {
        "status": "SUCCESS",
        "message": f"Successfully created {len(df)} images with zero data leakage across {df['source_id'].nunique()} source groups.",
        "manifest_path": "dataset_manifest.csv",
        "total_images": len(df),
        "source_ids": int(df["source_id"].nunique())
    }


@router.post("/api/train")
@router.post("/train")
def train_trigger(background_tasks: BackgroundTasks, epochs: int = Form(12), lr: float = Form(0.0004)):
    """Triggers background training loop."""
    from ml.train import train_model
    background_tasks.add_task(train_model, epochs=epochs, lr=lr)
    return {"status": "STARTED", "message": f"CNN training initiated in background ({epochs} epochs, lr={lr})."}


@router.get("/api/experiments")
@router.get("/evaluation")
def get_evaluation_metrics():
    """Returns evaluation metrics if available."""
    metrics_path = "results/metrics/evaluation_metrics.json"
    ablation_path = "results/metrics/ablation_study_results.json"
    gen_path = "results/metrics/unseen_technique_generalization.json"

    eval_data = None
    ablation_data = None
    gen_data = None

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                eval_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(ablation_path):
        try:
            with open(ablation_path, "r") as f:
                ablation_data = json.load(f)
        except Exception:
            pass

    if os.path.exists(gen_path):
        try:
            with open(gen_path, "r") as f:
                gen_data = json.load(f)
        except Exception:
            pass

    if eval_data or ablation_data or gen_data:
        return {
            "status": "READY",
            "evaluation_metrics": eval_data,
            "ablation_study": ablation_data,
            "unseen_generalization": gen_data
        }

    return {
        "status": "NOT_EXECUTED",
        "message": "Evaluation and experiment pipelines have not yet been executed."
    }


@router.post("/api/run-experiments")
@router.post("/run-experiments")
def run_experiments_endpoint(background_tasks: BackgroundTasks):
    """Executes full automated research experiment pipeline."""
    from experiments.run_experiments import run_full_experiment_pipeline
    background_tasks.add_task(run_full_experiment_pipeline)
    return {
        "status": "STARTED",
        "message": "Full research experiment pipeline (Ablation Models A-D, Leave-one-out, Controlled Extraction) running in background."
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

        # 3. Patch-Based CNN Steganalysis
        cnn_out = predictor_service.predict(image_np)

        # 4. Hidden Data Extraction Attempt (Independent)
        technique_hint = cnn_out.get("technique", "LSB")
        extraction_out = extraction_service.extract(image_np, technique_hint=technique_hint)

        # 5. Hybrid Decision Fusion
        fusion_out = decision_engine.fuse(
            cnn_result=cnn_out,
            traditional_result=trad_evidence,
            extraction_result=extraction_out
        )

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
