"""Shannon entropy analysis for overall image, individual channels, and LSB planes."""
import math
from typing import Dict, Any, Union
import numpy as np


def shannon_entropy(data: np.ndarray) -> float:
    """Calculates Shannon entropy in bits for an integer pixel array."""
    if data.size == 0:
        return 0.0

    # Count occurrences
    _, counts = np.unique(data, return_counts=True)
    probabilities = counts / data.size

    # Filter zero probabilities to avoid log2(0)
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_entropy(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Computes overall image entropy, channel-specific entropy (R, G, B),
    and LSB-plane entropy.
    """
    if len(image_np.shape) == 2:
        # Grayscale
        overall_entropy = shannon_entropy(image_np)
        lsb_plane = image_np & 1
        lsb_ent = shannon_entropy(lsb_plane)
        return {
            "overall_entropy": round(overall_entropy, 4),
            "channels": {
                "gray": {
                    "entropy": round(overall_entropy, 4),
                    "lsb_entropy": round(lsb_ent, 4),
                }
            },
            "average_lsb_entropy": round(lsb_ent, 4),
            "theoretical_max": 8.0,
            "interpretation": (
                "High entropy indicates high informational density or possible random noise/encryption."
                if overall_entropy > 7.5
                else "Normal natural image entropy range."
            ),
        }

    # RGB
    r_chan = image_np[:, :, 0]
    g_chan = image_np[:, :, 1]
    b_chan = image_np[:, :, 2]

    r_ent = shannon_entropy(r_chan)
    g_ent = shannon_entropy(g_chan)
    b_ent = shannon_entropy(b_chan)
    overall_ent = (r_ent + g_ent + b_ent) / 3.0

    r_lsb_ent = shannon_entropy(r_chan & 1)
    g_lsb_ent = shannon_entropy(g_chan & 1)
    b_lsb_ent = shannon_entropy(b_chan & 1)
    avg_lsb_ent = (r_lsb_ent + g_lsb_ent + b_lsb_ent) / 3.0

    return {
        "overall_entropy": round(overall_ent, 4),
        "channels": {
            "red": {
                "entropy": round(r_ent, 4),
                "lsb_entropy": round(r_lsb_ent, 4),
            },
            "green": {
                "entropy": round(g_ent, 4),
                "lsb_entropy": round(g_lsb_ent, 4),
            },
            "blue": {
                "entropy": round(b_ent, 4),
                "lsb_entropy": round(b_lsb_ent, 4),
            },
        },
        "average_lsb_entropy": round(avg_lsb_ent, 4),
        "theoretical_max": 8.0,
        "interpretation": (
            "LSB entropy near 1.0 indicates high randomness in least significant bits, consistent with encrypted or compressed steganographic payload."
            if avg_lsb_ent > 0.985
            else "LSB entropy is within typical natural image correlation margins."
        ),
    }


def calculate_channel_entropy(channel: np.ndarray) -> float:
    """Helper to return entropy of a single 2D channel."""
    return round(shannon_entropy(channel), 4)


def calculate_lsb_entropy(channel: np.ndarray) -> float:
    """Helper to return entropy of the bit-0 plane."""
    return round(shannon_entropy(channel & 1), 4)
