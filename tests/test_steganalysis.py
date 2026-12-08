"""Comprehensive unit and integration test suite verifying research requirements."""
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
from extraction.lsb_extractor import embed_lsb_message, extract_channel_bits, bits_to_bytes
from extraction.extraction_manager import ExtractionManager
from fusion.decision_engine import StegoDecisionEngine
from ml.predict import StegoPredictor
from ml.dataset import create_controlled_benchmark_dataset, split_dataset_by_source, embed_pvd_stego, embed_dct_stego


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

    # 1. Clean cover image (128x128)
    w, h = 128, 128
    cover_np = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            cover_np[y, x] = [x % 256, y % 256, (x + y) % 256]

    cover_path = str(uploads / "test_cover.png")
    Image.fromarray(cover_np).save(cover_path)

    # 2. Known LSB stego with secret flag
    secret_text = "FLAG{stego_research_verified_2026}"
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


def test_clean_cover_not_flagged(test_workspace):
    """Verifies that clean cover image is not automatically classified as stego."""
    img_np = np.array(Image.open(test_workspace["cover_path"]).convert("RGB"))
    engine = StegoDecisionEngine()
    predictor = StegoPredictor()

    lsb = analyze_lsb(img_np)
    entropy = calculate_entropy(img_np)
    chi = chi_square_attack(img_np)
    corr = calculate_pixel_correlation(img_np)

    trad = engine.compute_traditional_evidence_score(lsb, entropy, chi, corr)
    cnn = predictor.predict(img_np)
    fusion = engine.fuse(cnn, trad)

    # Clean cover should not be LIKELY STEGO
    assert fusion["classification"] in ["COVER", "UNCERTAIN"]


def test_known_lsb_stego_detected_and_extracted(test_workspace):
    """Verifies that known LSB stego image is detected and payload is correctly extracted."""
    img_np = np.array(Image.open(test_workspace["stego_path"]).convert("RGB"))
    manager = ExtractionManager(output_dir=test_workspace["extracted_dir"])
    result = manager.extract_payload(img_np, technique_hint="LSB")

    assert result["status"] == "SUCCESS"
    assert test_workspace["secret_text"] in result["recovered_text"]
    assert result["confidence"] >= 0.85
    assert len(result["candidates"]) > 0


def test_uncertain_classification():
    """Verifies that the fusion engine can return UNCERTAIN when signals are ambiguous."""
    engine = StegoDecisionEngine(stego_high_thresh=0.62, cover_low_thresh=0.38)
    # Ambiguous mid-level scores
    cnn_mid = {"stego_probability": 0.50, "technique": "UNKNOWN", "technique_probability": 0.5}
    trad_mid = {
        "traditional_evidence_score": 0.50,
        "detectors_agreement_count": 1,
        "components": {"texture_suppressor_applied": False}
    }
    fusion = engine.fuse(cnn_mid, trad_mid)
    assert fusion["classification"] == "UNCERTAIN"
    assert "UNCERTAIN is intentional" in fusion["explanation"]


def test_encrypted_binary_payload_handling(test_workspace):
    """Verifies that encrypted or high-entropy binary payload is detected without false decryption."""
    # Create random high-entropy payload
    rng = np.random.RandomState(99)
    random_bytes = rng.bytes(500)
    w, h = 128, 128
    carrier = np.zeros((h, w, 3), dtype=np.uint8)

    # Embed random bytes directly into LSB
    bits = []
    for b in random_bytes:
        for s in range(7, -1, -1):
            bits.append((b >> s) & 1)

    bit_idx = 0
    for y in range(h):
        for x in range(w):
            for c in range(3):
                if bit_idx < len(bits):
                    carrier[y, x, c] = bits[bit_idx]
                    bit_idx += 1

    manager = ExtractionManager(output_dir=test_workspace["extracted_dir"])
    res = manager.extract_payload(carrier, technique_hint="LSB")

    # Should detect binary payload without falsely claiming plain text
    assert res["status"] in ["PARTIAL", "FAILED"]
    if res["status"] == "PARTIAL":
        assert res["recovered_type"] == "BINARY"
        assert res["sha256"] is not None


def test_patch_based_large_image():
    """Verifies that large images are decomposed into un-interpolated native patches."""
    large_img = np.zeros((300, 400, 3), dtype=np.uint8)
    predictor = StegoPredictor()
    patches = predictor.extract_native_patches(large_img, patch_size=128, max_patches=16)

    assert len(patches) >= 4
    for p in patches:
        assert p["patch"].shape == (128, 128, 3)


def test_very_small_image():
    """Verifies that small images smaller than patch size are padded without interpolation."""
    small_img = np.ones((50, 60, 3), dtype=np.uint8) * 128
    predictor = StegoPredictor()
    patches = predictor.extract_native_patches(small_img, patch_size=128)

    assert len(patches) == 1
    assert patches[0]["patch"].shape == (128, 128, 3)


def test_source_level_split_no_leakage():
    """Verifies that all variations of a source_id stay in the same split partition."""
    import pandas as pd
    rows = []
    for s_idx in range(1, 21):
        s_id = f"SRC_{s_idx:03d}"
        for tech in ["COVER", "LSB", "PVD", "DCT"]:
            rows.append({"source_id": s_id, "image_path": f"{s_id}_{tech}.png", "label": 0 if tech == "COVER" else 1, "technique": tech})

    df = pd.DataFrame(rows)
    df_split = split_dataset_by_source(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    # Check that each source_id belongs to exactly one split
    for s_id, group in df_split.groupby("source_id"):
        assert group["split"].nunique() == 1, f"Data leakage detected! {s_id} spans multiple splits: {group['split'].unique()}"
