"""Unit and integration test suite for the steganalysis framework."""
import os
import shutil
import numpy as np
import pytest
from PIL import Image

from analysis.metadata import extract_metadata
from analysis.entropy import calculate_entropy
from analysis.chi_square import chi_square_attack
from analysis.pixel_correlation import calculate_pixel_correlation
from analysis.lsb_analysis import analyze_lsb
from analysis.bitplane_analysis import analyze_bitplanes
from extraction.lsb_extractor import embed_lsb_message, extract_raw_lsb_bits, bits_to_bytes
from extraction.extraction_manager import ExtractionManager
from fusion.decision_engine import StegoDecisionEngine
from ml.predict import StegoPredictor
from app.services.report_service import ReportService


@pytest.fixture(scope="session")
def test_workspace(tmp_path_factory):
    base_dir = tmp_path_factory.mktemp("stego_tests")
    uploads = base_dir / "uploads"
    extracted = base_dir / "extracted"
    bitplanes = base_dir / "bitplanes"
    reports = base_dir / "reports"

    uploads.mkdir(parents=True)
    extracted.mkdir(parents=True)
    bitplanes.mkdir(parents=True)
    reports.mkdir(parents=True)

    # 1. Generate clean cover image (100x100)
    w, h = 100, 100
    cover_np = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            cover_np[y, x] = [x % 256, y % 256, (x + y) % 256]

    cover_path = str(uploads / "test_cover.png")
    Image.fromarray(cover_np).save(cover_path)

    # 2. Generate LSB stego with known payload
    secret_text = "FORENSIC_RESEARCH_2026"
    stego_np = embed_lsb_message(cover_np, secret_text)
    stego_path = str(uploads / "test_stego_lsb.png")
    Image.fromarray(stego_np).save(stego_path)

    return {
        "cover_path": cover_path,
        "stego_path": stego_path,
        "secret_text": secret_text,
        "extracted_dir": str(extracted),
        "bitplane_dir": str(bitplanes),
        "reports_dir": str(reports),
    }


def test_metadata_extraction(test_workspace):
    meta = extract_metadata(test_workspace["cover_path"])
    assert meta["width"] == 100
    assert meta["height"] == 100
    assert meta["channels"] == 3
    assert len(meta["sha256"]) == 64
    assert meta["format"] in ["PNG", "JPEG"]


def test_entropy_analysis():
    img_np = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    ent = calculate_entropy(img_np)
    assert 0.0 <= ent["overall_entropy"] <= 8.0
    assert 0.0 <= ent["average_lsb_entropy"] <= 1.0


def test_chi_square_analysis():
    # Pristine gradient should show low indication score
    grad = np.tile(np.arange(128, dtype=np.uint8), (64, 1))
    grad_3d = np.stack([grad, grad, grad], axis=2)
    res = chi_square_attack(grad_3d)
    assert "average_indication_score" in res
    assert 0.0 <= res["average_indication_score"] <= 1.0


def test_pixel_correlation():
    img_np = np.ones((50, 50, 3), dtype=np.uint8) * 100
    corr = calculate_pixel_correlation(img_np)
    assert corr["overall_correlation"] == 1.0


def test_lsb_analysis():
    img_np = np.zeros((40, 40, 3), dtype=np.uint8)
    img_np[:, :, 0] = np.random.randint(0, 2, (40, 40))  # LSB randomly 0 or 1
    res = analyze_lsb(img_np)
    assert "red" in res
    assert 0.0 <= res["summary"]["lsb_anomaly_score"] <= 1.0


def test_bitplane_analysis(test_workspace):
    img = np.array(Image.open(test_workspace["cover_path"]).convert("RGB"))
    out = analyze_bitplanes(img, output_dir=test_workspace["bitplane_dir"], image_prefix="unit_test")
    assert out["analyzed_planes_count"] == 24
    assert "red" in out["channels"]
    assert len(out["channels"]["red"]) == 8


def test_lsb_embedding_and_extraction(test_workspace):
    stego_img = np.array(Image.open(test_workspace["stego_path"]).convert("RGB"))
    manager = ExtractionManager(output_dir=test_workspace["extracted_dir"])
    result = manager.extract_payload(stego_img, technique_hint="LSB")
    assert result["status"] == "SUCCESS"
    assert test_workspace["secret_text"] in result["recovered_text"]


def test_fusion_decision_engine():
    engine = StegoDecisionEngine()
    cnn_mock = {
        "classification": "STEGO",
        "stego_probability": 0.90,
        "technique": "LSB",
        "technique_probability": 0.88,
    }
    trad_mock = {
        "traditional_evidence_score": 0.85,
        "components": {
            "chi_square_score": 0.80,
            "lsb_anomaly_score": 0.85,
            "pixel_correlation_drop": 0.20,
            "lsb_entropy_score": 0.90,
            "bitplane_pattern_score": 0.40,
        }
    }
    fusion = engine.fuse(cnn_mock, trad_mock)
    assert fusion["classification"] == "LIKELY STEGO"
    assert fusion["final_fusion_score"] >= 0.65
    assert fusion["technique"] == "LSB"


def test_report_service(test_workspace):
    service = ReportService(reports_dir=test_workspace["reports_dir"])
    rep = service.generate_report(
        image_info={"filename": "sample.png", "sha256": "abc12345"},
        metadata={"dimensions": "100x100"},
        traditional={"evidence": "sample"},
        cnn={"classification": "COVER"},
        fusion={"classification": "COVER", "confidence_percentage": 95.0},
        extraction={"status": "FAILED"},
        bitplanes={"analyzed_planes_count": 24, "suspicious_patterns": []}
    )
    assert os.path.exists(rep["json_path"])
    assert os.path.exists(rep["html_path"])
