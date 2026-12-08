"""Regular/Singular (RS) Steganalysis Module (Fridrich, Goljan, Du 2001).
Evaluates relative variation under spatial flipping masks to estimate hidden LSB payload length.
In natural images, group symmetry R_M ≈ R_{-M} and S_M ≈ S_{-M} holds even in textured regions,
providing robust protection against false positives.
"""
from typing import Dict, Any, Tuple
import numpy as np


def evaluate_rs_channel(channel: np.ndarray, mask: Tuple[int, ...] = (0, 1, 1, 0)) -> Dict[str, Any]:
    """
    Evaluates Regular (R) and Singular (S) groups under mask M and -M for a 2D channel.
    Mask M = [0, 1, 1, 0].
    Flipping functions:
      F1(x) = x ^ 1
      F-1(x) = x - 1 if x is even, x + 1 if x is odd (clamped to [0, 255])
      F0(x) = x
    """
    h, w = channel.shape
    arr = channel.astype(np.int32)
    m_len = len(mask)

    def f_variation(g):
        return np.sum(np.abs(np.diff(g, axis=-1)), axis=-1)

    def flip_1(x):
        return x ^ 1

    def flip_neg1(x):
        res = np.where((x % 2) == 0, x - 1, x + 1)
        return np.clip(res, 0, 255)

    # Reshape horizontal rows into groups of m_len
    valid_cols = (w // m_len) * m_len
    if valid_cols < m_len or h == 0:
        return {
            "r_m": 0.5,
            "s_m": 0.5,
            "r_neg_m": 0.5,
            "s_neg_m": 0.5,
            "estimated_payload": 0.0,
            "is_symmetric": True,
            "indication_score": 0.0,
        }

    groups = arr[:, :valid_cols].reshape(-1, m_len)
    total_groups = groups.shape[0]

    # Baseline variation
    f_orig = f_variation(groups)

    # Group under Mask M (F1)
    g_m = groups.copy()
    for i, m_val in enumerate(mask):
        if m_val == 1:
            g_m[:, i] = flip_1(g_m[:, i])
    f_m = f_variation(g_m)

    r_m = float(np.sum(f_m > f_orig)) / total_groups
    s_m = float(np.sum(f_m < f_orig)) / total_groups

    # Group under Mask -M (F-1)
    g_neg_m = groups.copy()
    for i, m_val in enumerate(mask):
        if m_val == 1:
            g_neg_m[:, i] = flip_neg1(g_neg_m[:, i])
    f_neg_m = f_variation(g_neg_m)

    r_neg_m = float(np.sum(f_neg_m > f_orig)) / total_groups
    s_neg_m = float(np.sum(f_neg_m < f_orig)) / total_groups

    d0 = r_m - s_m
    d1 = r_neg_m - s_neg_m

    # Symmetry test for natural images: R_M ≈ R_{-M}
    diff_r = abs(r_m - r_neg_m)
    diff_s = abs(s_m - s_neg_m)
    is_symmetric = (diff_r < 0.03 and diff_s < 0.03)

    # RS polynomial payload estimation: p = (d0 - d1) / (d1 + d0)
    denom = d1 + d0
    if abs(denom) > 1e-5:
        p_est = abs((d0 - d1) / denom)
    else:
        p_est = 0.0

    p_est = float(np.clip(p_est, 0.0, 1.0))

    # In symmetric cover images, suppress residual numerical noise
    if is_symmetric and p_est < 0.04:
        p_est = 0.0

    indication_score = float(np.clip(p_est * 1.5, 0.0, 1.0))

    return {
        "r_m": round(r_m, 4),
        "s_m": round(s_m, 4),
        "r_neg_m": round(r_neg_m, 4),
        "s_neg_m": round(s_neg_m, 4),
        "estimated_payload": round(p_est, 4),
        "is_symmetric": is_symmetric,
        "indication_score": round(indication_score, 4),
    }


def analyze_rs(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Executes RS Steganalysis across channels.
    """
    results = {}
    payloads = []
    scores = []

    if len(image_np.shape) == 2:
        res = evaluate_rs_channel(image_np)
        results["gray"] = res
        payloads.append(res["estimated_payload"])
        scores.append(res["indication_score"])
    else:
        for idx, name in enumerate(["red", "green", "blue"]):
            res = evaluate_rs_channel(image_np[:, :, idx])
            results[name] = res
            payloads.append(res["estimated_payload"])
            scores.append(res["indication_score"])

    avg_payload = float(np.mean(payloads)) if payloads else 0.0
    avg_score = float(np.mean(scores)) if scores else 0.0

    if avg_payload > 0.15:
        interp = f"RS analysis detects significant group asymmetry. Estimated hidden LSB payload: {avg_payload*100:.1f}% capacity."
    elif avg_payload > 0.04:
        interp = f"RS analysis detects slight asymmetry. Low-capacity payload suspected (~{avg_payload*100:.1f}%)."
    else:
        interp = "RS symmetry holds (R_M ≈ R_{-M}). Specimen is consistent with an unaltered cover image."

    return {
        "channels": results,
        "average_estimated_payload": round(avg_payload, 4),
        "indication_score": round(avg_score, 4),
        "interpretation": interp,
        "scientific_reference": "Fridrich, Goljan, Du (2001) - Reliable Detection of LSB Steganography in Color and Grayscale Images.",
    }
