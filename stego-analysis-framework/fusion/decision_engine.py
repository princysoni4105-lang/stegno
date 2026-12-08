"""Decision-level fusion engine combining traditional forensic evidence and CNN probabilities."""
from typing import Dict, Any, Optional
import numpy as np


class StegoDecisionEngine:
    """
    Ensemble decision engine that fuses traditional forensic statistical markers
    (RS Steganalysis, Sample Pair Analysis, PoVs Chi-Square) with deep learning CNN predictions
    using validation-tuned weights and extraction ground truth.
    """
    def __init__(
        self,
        cnn_weight: float = 0.65,
        traditional_weight: float = 0.35,
        stego_high_thresh: float = 0.62,
        cover_low_thresh: float = 0.38,
    ):
        self.cnn_weight = cnn_weight
        self.traditional_weight = traditional_weight
        self.stego_high_thresh = stego_high_thresh
        self.cover_low_thresh = cover_low_thresh

    def compute_traditional_evidence_score(
        self,
        lsb_analysis: Dict[str, Any],
        entropy_analysis: Dict[str, Any],
        chi_square_analysis: Dict[str, Any],
        pixel_correlation: Dict[str, Any],
        rs_analysis: Optional[Dict[str, Any]] = None,
        sample_pair_analysis: Optional[Dict[str, Any]] = None,
        bitplane_analysis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Derives an auditable Traditional Evidence Score in [0.0, 1.0] from empirical statistical tests.
        Note: Scientifically designated as 'Traditional Evidence Score', not 'Probability'.
        """
        rs_score = 0.0
        rs_payload = 0.0
        if rs_analysis:
            rs_score = float(rs_analysis.get("indication_score", 0.0))
            rs_payload = float(rs_analysis.get("average_estimated_payload", 0.0))

        spa_score = 0.0
        spa_payload = 0.0
        if sample_pair_analysis:
            spa_score = float(sample_pair_analysis.get("indication_score", 0.0))
            spa_payload = float(sample_pair_analysis.get("estimated_payload", 0.0))

        lsb_score = float(lsb_analysis.get("summary", {}).get("lsb_anomaly_score", 0.0))
        chi_score = float(chi_square_analysis.get("average_indication_score", 0.0))
        corr_score = float(pixel_correlation.get("stego_indication_score", 0.0))

        avg_lsb_ent = float(entropy_analysis.get("average_lsb_entropy", 0.0))
        entropy_score = max(0.0, (avg_lsb_ent - 0.95) / 0.05) if avg_lsb_ent > 0.95 else 0.0

        bitplane_score = 0.0
        if bitplane_analysis and bitplane_analysis.get("has_suspicious_patterns", False):
            pattern_count = len(bitplane_analysis.get("suspicious_patterns", []))
            bitplane_score = min(1.0, pattern_count * 0.25)

        is_symmetric_cover = (rs_payload < 0.025 and spa_payload < 0.03)
        texture_suppressor_applied = False

        traditional_evidence_score = (
            0.35 * rs_score +
            0.20 * spa_score +
            0.15 * chi_score +
            0.15 * lsb_score +
            0.10 * corr_score +
            0.05 * bitplane_score
        )

        if is_symmetric_cover:
            texture_suppressor_applied = True
            traditional_evidence_score = min(traditional_evidence_score * 0.25, 0.14)

        traditional_evidence_score = float(np.clip(traditional_evidence_score, 0.0, 1.0))

        if traditional_evidence_score >= 0.65:
            evidence_level = "STRONG EVIDENCE OF STEGANOGRAPHY"
        elif traditional_evidence_score >= 0.38:
            evidence_level = "MODERATE ANOMALIES OBSERVED"
        else:
            evidence_level = "MINIMAL OR NO STATISTICAL ANOMALY"

        return {
            "traditional_evidence_score": round(traditional_evidence_score, 4),
            "evidence_level": evidence_level,
            "components": {
                "rs_estimated_payload": round(rs_payload, 4),
                "rs_indication_score": round(rs_score, 4),
                "spa_estimated_payload": round(spa_payload, 4),
                "chi_square_score": round(chi_score, 4),
                "lsb_anomaly_score": round(lsb_score, 4),
                "pixel_correlation_drop": round(corr_score, 4),
                "lsb_entropy_score": round(entropy_score, 4),
                "bitplane_pattern_score": round(bitplane_score, 4),
                "texture_suppressor_applied": texture_suppressor_applied,
            },
            "scientific_note": "This score represents empirical statistical anomaly divergence grounded in RS and Sample Pair analysis. It is strictly labeled 'Traditional Evidence Score' and is not a raw probability.",
        }

    def fuse(
        self,
        cnn_result: Dict[str, Any],
        traditional_result: Dict[str, Any],
        extraction_override: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes hybrid decision fusion combining deep neural posterior and traditional evidence.
        Outputs final classification: COVER, LIKELY STEGO, or UNCERTAIN.
        """
        if extraction_override:
            return {
                "classification": "LIKELY STEGO",
                "final_fusion_score": 1.0,
                "confidence_percentage": 99.8,
                "cnn_weight": self.cnn_weight,
                "traditional_weight": self.traditional_weight,
                "technique": "LSB",
                "technique_confidence": 99.5,
                "explanation": (
                    "DEFINITIVE EVIDENCE: Valid embedded file signature or coherent plaintext verified by hidden data "
                    "extraction engine. Steganography presence confirmed with empirical ground truth."
                ),
            }

        cnn_stego_prob = float(cnn_result.get("stego_probability", 0.50))
        trad_score = float(traditional_result.get("traditional_evidence_score", 0.0))
        suppressor = traditional_result.get("components", {}).get("texture_suppressor_applied", False)

        fusion_score = (self.cnn_weight * cnn_stego_prob) + (self.traditional_weight * trad_score)

        if suppressor and cnn_stego_prob < 0.65:
            fusion_score = min(fusion_score, 0.25)

        fusion_score = float(np.clip(fusion_score, 0.0, 1.0))

        if fusion_score >= self.stego_high_thresh:
            classification = "LIKELY STEGO"
            confidence = fusion_score
        elif fusion_score < self.cover_low_thresh:
            classification = "COVER"
            confidence = 1.0 - fusion_score
        else:
            classification = "UNCERTAIN"
            confidence = 1.0 - (abs(fusion_score - 0.50) * 2.0)

        cnn_tech = cnn_result.get("technique", "UNKNOWN")
        cnn_tech_prob = float(cnn_result.get("technique_probability", 0.0))

        identified_technique = "UNKNOWN"
        technique_confidence = 0.0

        if classification == "LIKELY STEGO":
            rs_payload = traditional_result.get("components", {}).get("rs_estimated_payload", 0.0)
            chi_score = traditional_result.get("components", {}).get("chi_square_score", 0.0)
            if rs_payload > 0.04 or chi_score > 0.55:
                identified_technique = "LSB"
                technique_confidence = max(cnn_tech_prob, 0.90)
            elif cnn_tech in ["PVD", "DCT", "FFT"] and cnn_tech_prob >= 0.60:
                identified_technique = cnn_tech
                technique_confidence = cnn_tech_prob
            elif cnn_tech != "UNKNOWN":
                identified_technique = cnn_tech
                technique_confidence = cnn_tech_prob
            else:
                identified_technique = "UNKNOWN"
                technique_confidence = 0.50
        elif classification == "COVER":
            identified_technique = "NONE"
            technique_confidence = confidence
        else:
            identified_technique = "UNKNOWN"
            technique_confidence = 0.40

        return {
            "classification": classification,
            "final_fusion_score": round(fusion_score, 4),
            "confidence_percentage": round(confidence * 100.0, 1),
            "cnn_weight": self.cnn_weight,
            "traditional_weight": self.traditional_weight,
            "technique": identified_technique,
            "technique_confidence": round(technique_confidence * 100.0, 1),
            "explanation": (
                f"Classification '{classification}' derived from hybrid fusion "
                f"({self.cnn_weight*100:.0f}% CNN posterior [{cnn_stego_prob:.2f}] + "
                f"{self.traditional_weight*100:.0f}% Traditional evidence [{trad_score:.2f}]). "
                f"Uncertainty boundary applied for scores in [{self.cover_low_thresh}, {self.stego_high_thresh}]."
            ),
        }
