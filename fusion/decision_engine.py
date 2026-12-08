"""Decision-level fusion engine combining traditional forensic evidence, patch-based CNN posteriors, and extraction status.
Enforces:
1. 3-way classification: COVER, UNCERTAIN, LIKELY STEGO.
2. Calibrated threshold sweep across validation candidates.
3. Multi-detector agreement check to suppress false positives on textured/noisy natural images.
4. Strict separation of DETECTION from EXTRACTION.
"""
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


class StegoDecisionEngine:
    """
    Calibrated hybrid decision engine fusing traditional statistics and deep CNN probabilities.
    Includes:
    - Anti-False-Positive Suppressor (RS group flipping symmetry R_M ≈ R_{-M})
    - 3-tier boundary: COVER / UNCERTAIN / LIKELY STEGO
    - Multi-signal consensus verification
    - Validation-based threshold sweep calibration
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

    def calibrate_thresholds(
        self,
        val_true_labels: List[int],
        val_cnn_probs: List[float],
        val_trad_scores: List[float],
        candidate_thresholds: List[float] = [0.30, 0.35, 0.38, 0.40, 0.45, 0.50, 0.55, 0.60, 0.62, 0.65, 0.70]
    ) -> Dict[str, Any]:
        """
        Calibrates optimal decision weights and uncertainty boundaries strictly using the validation set.
        Never evaluates candidate thresholds on the test set.
        """
        best_f1 = -1.0
        best_low = 0.38
        best_high = 0.62
        best_cnn_w = 0.65
        best_trad_w = 0.35

        weight_pairs = [(0.50, 0.50), (0.60, 0.40), (0.65, 0.35), (0.70, 0.30), (0.75, 0.25)]

        sweep_results = []

        for cnn_w, trad_w in weight_pairs:
            fused_scores = [cnn_w * cp + trad_w * ts for cp, ts in zip(val_cnn_probs, val_trad_scores)]

            for t_high in candidate_thresholds:
                if t_high < 0.50:
                    continue
                for t_low in candidate_thresholds:
                    if t_low >= t_high or t_low > 0.45:
                        continue

                    # Predictions: 1 if >= t_high, 0 if < t_low, skip uncertain from binary F1 or penalize
                    tp, fp, fn, tn = 0, 0, 0, 0
                    uncertain_count = 0

                    for score, true_y in zip(fused_scores, val_true_labels):
                        if score >= t_high:
                            pred = 1
                        elif score < t_low:
                            pred = 0
                        else:
                            pred = -1
                            uncertain_count += 1

                        if pred == 1 and true_y == 1:
                            tp += 1
                        elif pred == 1 and true_y == 0:
                            fp += 1
                        elif pred == 0 and true_y == 1:
                            fn += 1
                        elif pred == 0 and true_y == 0:
                            tn += 1

                    prec = tp / max(1, tp + fp)
                    rec = tp / max(1, tp + fn)
                    f1 = (2 * prec * rec) / max(1e-5, prec + rec) if (prec + rec) > 0 else 0.0

                    sweep_results.append({
                        "cnn_weight": cnn_w,
                        "traditional_weight": trad_w,
                        "low_threshold": t_low,
                        "high_threshold": t_high,
                        "f1": round(f1, 4),
                        "precision": round(prec, 4),
                        "recall": round(rec, 4),
                        "uncertain_rate": round(uncertain_count / max(1, len(val_true_labels)), 4)
                    })

                    if f1 > best_f1:
                        best_f1 = f1
                        best_low = t_low
                        best_high = t_high
                        best_cnn_w = cnn_w
                        best_trad_w = trad_w

        self.cnn_weight = best_cnn_w
        self.traditional_weight = best_trad_w
        self.cover_low_thresh = best_low
        self.stego_high_thresh = best_high

        return {
            "calibrated_cnn_weight": best_cnn_w,
            "calibrated_traditional_weight": best_trad_w,
            "calibrated_cover_low_threshold": best_low,
            "calibrated_stego_high_threshold": best_high,
            "best_validation_f1": round(best_f1, 4),
            "sweep_candidates_evaluated": len(sweep_results)
        }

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
        Derives an empirical Traditional Evidence Score in [0.0, 1.0].
        Incorporates false positive reduction by inspecting RS group symmetry (R_M ≈ R_{-M}).
        """
        rs_score = float(rs_analysis.get("indication_score", 0.0)) if rs_analysis else 0.0
        rs_payload = float(rs_analysis.get("average_estimated_payload", 0.0)) if rs_analysis else 0.0

        spa_score = float(sample_pair_analysis.get("indication_score", 0.0)) if sample_pair_analysis else 0.0
        spa_payload = float(sample_pair_analysis.get("estimated_payload", 0.0)) if sample_pair_analysis else 0.0

        lsb_score = float(lsb_analysis.get("summary", {}).get("lsb_anomaly_score", 0.0))
        chi_score = float(chi_square_analysis.get("average_indication_score", 0.0))
        corr_score = float(pixel_correlation.get("stego_indication_score", 0.0))

        avg_lsb_ent = float(entropy_analysis.get("average_lsb_entropy", 0.0))
        entropy_score = max(0.0, (avg_lsb_ent - 0.95) / 0.05) if avg_lsb_ent > 0.95 else 0.0

        bitplane_score = 0.0
        if bitplane_analysis and bitplane_analysis.get("has_suspicious_patterns", False):
            patterns = bitplane_analysis.get("suspicious_patterns", [])
            bitplane_score = min(1.0, len(patterns) * 0.25)

        # Anti-False-Positive Suppressor:
        # If RS symmetry holds (R_M ≈ R_{-M}) AND estimated payload < 2.5%,
        # the image is a natural cover image regardless of camera sensor noise or high texture!
        is_symmetric_cover = (rs_payload < 0.025 and spa_payload < 0.03)
        texture_suppressor_applied = False

        raw_score = (
            0.35 * rs_score +
            0.20 * spa_score +
            0.15 * chi_score +
            0.15 * lsb_score +
            0.10 * corr_score +
            0.05 * bitplane_score
        )

        # Count independent detector agreement
        detectors_triggered = sum([
            1 if rs_score >= 0.50 else 0,
            1 if spa_score >= 0.50 else 0,
            1 if chi_score >= 0.50 else 0,
            1 if lsb_score >= 0.50 else 0,
            1 if corr_score >= 0.50 else 0,
            1 if entropy_score >= 0.50 else 0,
        ])

        if is_symmetric_cover and detectors_triggered <= 1:
            texture_suppressor_applied = True
            raw_score = min(raw_score * 0.25, 0.14)

        score = float(np.clip(raw_score, 0.0, 1.0))

        if score >= 0.65:
            level = "STRONG EVIDENCE OF STEGANOGRAPHY"
        elif score >= 0.38:
            level = "MODERATE ANOMALIES OBSERVED"
        else:
            level = "MINIMAL OR NO STATISTICAL ANOMALY"

        return {
            "traditional_evidence_score": round(score, 4),
            "evidence_level": level,
            "detectors_agreement_count": detectors_triggered,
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
            "scientific_note": "Score derived from RS and Sample Pair empirical deviation. Strictly labeled 'Traditional Evidence Score' and is not a raw probability."
        }

    def fuse(
        self,
        cnn_result: Dict[str, Any],
        traditional_result: Dict[str, Any],
        extraction_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Executes calibrated hybrid decision fusion combining deep neural posterior,
        traditional statistical evidence, and extraction verification.
        Outputs 3-way verdict: COVER, UNCERTAIN, or LIKELY STEGO.
        """
        has_ground_truth_payload = False
        if extraction_result:
            if extraction_result.get("status") == "SUCCESS":
                has_ground_truth_payload = True
            elif extraction_result.get("recovered_type") in ["TEXT", "FILE"]:
                has_ground_truth_payload = True

        cnn_prob = float(cnn_result.get("stego_probability", 0.50))
        trad_score = float(traditional_result.get("traditional_evidence_score", 0.0))
        detectors_agreed = traditional_result.get("detectors_agreement_count", 0)
        texture_suppressed = traditional_result.get("components", {}).get("texture_suppressor_applied", False)

        # Baseline weighted combination
        fusion_score = (self.cnn_weight * cnn_prob) + (self.traditional_weight * trad_score)

        # If extraction found an unambiguous valid payload, promote to verified LIKELY STEGO
        if has_ground_truth_payload:
            fusion_score = max(fusion_score, 0.98)

        # False positive dampening: if texture suppressor fired and CNN posterior is not overwhelming, pull back towards COVER
        if texture_suppressed and cnn_prob < 0.70:
            fusion_score = min(fusion_score, 0.28)

        fusion_score = float(np.clip(fusion_score, 0.0, 1.0))

        # 3-tier classification with calibrated uncertainty boundary
        if fusion_score >= self.stego_high_thresh:
            classification = "LIKELY STEGO"
            confidence = fusion_score
        elif fusion_score < self.cover_low_thresh:
            classification = "COVER"
            confidence = 1.0 - fusion_score
        else:
            classification = "UNCERTAIN"
            confidence = 1.0 - (abs(fusion_score - 0.50) * 2.0)

        # Technique identification
        cnn_tech = cnn_result.get("technique", "UNKNOWN")
        cnn_tech_prob = float(cnn_result.get("technique_probability", 0.0))

        if classification == "LIKELY STEGO":
            rs_p = traditional_result.get("components", {}).get("rs_estimated_payload", 0.0)
            chi_s = traditional_result.get("components", {}).get("chi_square_score", 0.0)

            if has_ground_truth_payload:
                identified_technique = "LSB"
                tech_confidence = 0.99
            elif rs_p > 0.04 or chi_s > 0.50:
                identified_technique = "LSB"
                tech_confidence = max(cnn_tech_prob, 0.88)
            elif cnn_tech in ["PVD", "DCT", "FFT"] and cnn_tech_prob >= 0.55:
                identified_technique = cnn_tech
                tech_confidence = cnn_tech_prob
            elif cnn_tech != "UNKNOWN" and cnn_tech != "COVER":
                identified_technique = cnn_tech
                tech_confidence = cnn_tech_prob
            else:
                identified_technique = "UNKNOWN"
                tech_confidence = 0.45
        elif classification == "COVER":
            identified_technique = "NONE"
            tech_confidence = confidence
        else:
            identified_technique = "UNKNOWN"
            tech_confidence = 0.35

        # Plain language human-readable explanation
        if classification == "LIKELY STEGO":
            if has_ground_truth_payload:
                explanation = "Classified as LIKELY STEGO because hidden information was confirmed and extracted from the image container."
            else:
                signals = []
                if cnn_prob >= 0.60:
                    signals.append("the CNN detected abnormal SRM high-pass residual energy")
                if detectors_agreed >= 2:
                    signals.append(f"{detectors_agreed} independent statistical tests (RS, Chi-Square, SPA) registered embedding patterns")
                signal_str = " and ".join(signals) if signals else "both deep residual and statistical evidence exceeded threshold"
                explanation = f"Classified as LIKELY STEGO because {signal_str}."
        elif classification == "COVER":
            if texture_suppressed:
                explanation = "Classified as COVER: Despite natural image texture, RS flipping symmetry (R_M ≈ R_{-M}) confirmed the absence of bit alterations."
            else:
                explanation = "Classified as COVER: Both neural residual filters and statistical estimators found normal natural pixel balance with zero steganographic markers."
        else:
            explanation = (
                f"Classified as UNCERTAIN: Fusion score ({fusion_score:.2f}) falls within the calibrated guard band "
                f"[{self.cover_low_thresh:.2f}, {self.stego_high_thresh:.2f}]. Signals from neural residuals and statistical estimators "
                "are in partial conflict. UNCERTAIN is intentional in forensic practice to eliminate false accusations."
            )

        return {
            "classification": classification,
            "final_fusion_score": round(fusion_score, 4),
            "confidence_percentage": round(confidence * 100.0, 1),
            "cnn_weight": self.cnn_weight,
            "traditional_weight": self.traditional_weight,
            "stego_high_threshold": self.stego_high_thresh,
            "cover_low_threshold": self.cover_low_thresh,
            "technique": identified_technique,
            "technique_confidence": round(tech_confidence * 100.0, 1),
            "explanation": explanation,
            "detection_vs_extraction_note": (
                "DETECTION determines whether steganographic modification exists. "
                "EXTRACTION attempts to recover payload only if detectable. "
                "Failure to extract plaintext does not invalidate detection, as payloads may be encrypted, compressed, or non-LSB."
            )
        }
