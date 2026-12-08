"""Least Significant Bit (LSB) statistical analysis module with texture sensitivity awareness."""
from typing import Dict, Any
import numpy as np


def analyze_channel_lsb(channel: np.ndarray) -> Dict[str, Any]:
    """
    Extracts and evaluates statistical properties of the bit-0 plane of a channel.
    """
    lsb_plane = (channel & 1).astype(np.uint8)
    total_pixels = lsb_plane.size

    count_zeros = int(np.count_nonzero(lsb_plane == 0))
    count_ones = int(np.count_nonzero(lsb_plane == 1))

    zero_pct = (count_zeros / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    one_pct = (count_ones / total_pixels) * 100.0 if total_pixels > 0 else 0.0

    # LSB Shannon Entropy
    p0 = zero_pct / 100.0
    p1 = one_pct / 100.0
    if p0 > 0 and p1 > 0:
        lsb_entropy = -(p0 * np.log2(p0) + p1 * np.log2(p1))
    else:
        lsb_entropy = 0.0

    # Neighboring pixel transitions along rows in LSB plane
    diff_h = np.abs(lsb_plane[:, :-1].astype(int) - lsb_plane[:, 1:].astype(int))
    transition_rate = float(np.mean(diff_h))

    balance_deviation = abs(50.0 - zero_pct)

    return {
        "zero_percentage": round(zero_pct, 2),
        "one_percentage": round(one_pct, 2),
        "entropy": round(float(lsb_entropy), 4),
        "zero_count": count_zeros,
        "one_count": count_ones,
        "balance_deviation": round(balance_deviation, 2),
        "transition_rate": round(transition_rate, 4),
        "histogram": {
            "0": count_zeros,
            "1": count_ones,
        },
    }


def analyze_lsb(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Analyzes the LSB plane across all color channels and derives a calibrated composite LSB anomaly score.
    """
    results: Dict[str, Any] = {}
    entropies = []
    transition_rates = []
    deviations = []

    if len(image_np.shape) == 2:
        res = analyze_channel_lsb(image_np)
        results["gray"] = res
        entropies.append(res["entropy"])
        transition_rates.append(res["transition_rate"])
        deviations.append(res["balance_deviation"])
    else:
        for idx, name in enumerate(["red", "green", "blue"]):
            res = analyze_channel_lsb(image_np[:, :, idx])
            results[name] = res
            entropies.append(res["entropy"])
            transition_rates.append(res["transition_rate"])
            deviations.append(res["balance_deviation"])

    avg_entropy = float(np.mean(entropies))
    avg_trans = float(np.mean(transition_rates))
    avg_dev = float(np.mean(deviations))

    # Steganography indicators:
    # Requires high entropy (>0.95), low deviation (<2.5%), AND transition rate close to 0.50
    entropy_score = max(0.0, (avg_entropy - 0.95) / 0.05)
    balance_score = max(0.0, 1.0 - (avg_dev / 2.5))
    trans_score = max(0.0, 1.0 - abs(0.50 - avg_trans) / 0.15)

    lsb_stego_score = float(np.clip(
        0.4 * entropy_score + 0.3 * balance_score + 0.3 * trans_score,
        0.0,
        1.0
    ))

    return {
        **results,
        "summary": {
            "average_lsb_entropy": round(avg_entropy, 4),
            "average_transition_rate": round(avg_trans, 4),
            "average_balance_deviation": round(avg_dev, 2),
            "lsb_anomaly_score": round(lsb_stego_score, 4),
            "interpretation": (
                "LSB bit distribution exhibits near-perfect 50/50 balance and maximum entropy (~1.0), strongly resembling a pseudorandom or compressed steganographic payload."
                if lsb_stego_score > 0.80
                else "LSB bit distribution aligns with normal spatial image continuity."
            ),
        }
    }
