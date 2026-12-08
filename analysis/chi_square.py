"""Chi-Square steganalysis based on Pairs of Values (PoVs) statistical testing."""
from typing import Dict, Any
import numpy as np


def calculate_pov_chi_square(channel: np.ndarray) -> Dict[str, Any]:
    """
    Performs Pairs of Values (PoVs) Chi-Square test on a single color channel.
    Pairs (2k, 2k+1) for k in [0, 127] are evaluated.
    In pristine natural images, frequencies of 2k and 2k+1 differ according to gradient.
    In sequential LSB steganograms, frequencies approach parity.
    """
    flat = channel.flatten()
    hist = np.bincount(flat, minlength=256)

    chi_stat = 0.0
    valid_pairs = 0

    for k in range(128):
        n_even = hist[2 * k]
        n_odd = hist[2 * k + 1]
        sum_pair = n_even + n_odd

        # Minimum observations to avoid division instability
        if sum_pair > 20:
            expected = sum_pair / 2.0
            term = ((n_even - expected) ** 2) / expected
            chi_stat += term
            valid_pairs += 1

    df = max(1, valid_pairs - 1)
    ratio = chi_stat / df if df > 0 else 1.0

    # Calibrated indication score:
    # In pristine cover images, natural gradients produce chi_stat / df >> 1.0.
    # In equalized steganograms, ratio drops toward 0.5 - 1.0.
    score = 0.0
    if ratio < 1.2 and flat.size > 2000:
        score = float(np.clip((1.2 - ratio) / 0.8, 0.0, 1.0))

    p_value = float(1.0 / (1.0 + np.exp(ratio - 1.0)))

    return {
        "chi_square_statistic": round(float(chi_stat), 4),
        "degrees_of_freedom": int(df),
        "p_value": round(p_value, 6),
        "chi_to_df_ratio": round(float(ratio), 4),
        "indication_score": round(score, 4),
    }


def chi_square_attack(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Executes Chi-Square steganalysis across all active channels.
    """
    results_by_channel = {}
    indication_scores = []

    if len(image_np.shape) == 2:
        res = calculate_pov_chi_square(image_np)
        results_by_channel["gray"] = res
        indication_scores.append(res["indication_score"])
    else:
        channel_names = ["red", "green", "blue"]
        for idx, name in enumerate(channel_names):
            res = calculate_pov_chi_square(image_np[:, :, idx])
            results_by_channel[name] = res
            indication_scores.append(res["indication_score"])

    avg_score = float(np.mean(indication_scores)) if indication_scores else 0.0

    if avg_score >= 0.70:
        interpretation = (
            "Elevated pair equalization detected across channels. "
            "Statistical distribution displays characteristics of spatial LSB modification."
        )
    elif avg_score >= 0.40:
        interpretation = (
            "Moderate pair distribution variance. Inconclusive on Chi-Square alone; "
            "corroboration with RS analysis required."
        )
    else:
        interpretation = (
            "Natural pair distribution observed. No significant evidence of sequential LSB replacement found."
        )

    return {
        "channels": results_by_channel,
        "average_indication_score": round(avg_score, 4),
        "interpretation": interpretation,
        "note": "Chi-Square analysis evaluates statistical pairing anomalies (PoVs). It serves as supporting forensic evidence and must not be used alone as a definitive steganography verdict.",
    }
