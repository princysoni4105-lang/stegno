"""Adjacent pixel correlation analysis in horizontal, vertical, and diagonal directions."""
from typing import Dict, Any
import numpy as np


def compute_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Calculates Pearson correlation coefficient between two 1D arrays."""
    if len(x) < 2 or len(y) < 2:
        return 1.0

    x = x.astype(np.float64)
    y = y.astype(np.float64)

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    diff_x = x - mean_x
    diff_y = y - mean_y

    numerator = np.sum(diff_x * diff_y)
    denominator = np.sqrt(np.sum(diff_x**2) * np.sum(diff_y**2))

    if denominator == 0:
        return 1.0

    r = numerator / denominator
    return float(np.clip(r, -1.0, 1.0))


def channel_pixel_correlation(channel: np.ndarray) -> Dict[str, float]:
    """
    Computes horizontal, vertical, and diagonal correlation of neighboring pixels
    in a 2D single-channel matrix.
    """
    h, w = channel.shape

    # Horizontal pairs: (x, y) and (x, y + 1)
    h_x = channel[:, :-1].flatten()
    h_y = channel[:, 1:].flatten()
    r_horizontal = compute_pearson_r(h_x, h_y)

    # Vertical pairs: (x, y) and (x + 1, y)
    v_x = channel[:-1, :].flatten()
    v_y = channel[1:, :].flatten()
    r_vertical = compute_pearson_r(v_x, v_y)

    # Diagonal pairs: (x, y) and (x + 1, y + 1)
    d_x = channel[:-1, :-1].flatten()
    d_y = channel[1:, 1:].flatten()
    r_diagonal = compute_pearson_r(d_x, d_y)

    mean_r = (r_horizontal + r_vertical + r_diagonal) / 3.0

    return {
        "horizontal": round(r_horizontal, 4),
        "vertical": round(r_vertical, 4),
        "diagonal": round(r_diagonal, 4),
        "average": round(mean_r, 4),
    }


def calculate_pixel_correlation(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Calculates pixel correlation across all available image channels.
    """
    results: Dict[str, Any] = {}
    averages = []

    if len(image_np.shape) == 2:
        corr = channel_pixel_correlation(image_np)
        results["gray"] = corr
        averages.append(corr["average"])
    else:
        channel_names = ["red", "green", "blue"]
        for idx, name in enumerate(channel_names):
            corr = channel_pixel_correlation(image_np[:, :, idx])
            results[name] = corr
            averages.append(corr["average"])

    overall_avg = float(np.mean(averages)) if averages else 1.0

    # Natural uncompressed or lossless images typically exhibit r > 0.92
    # Heavy steganography or random noise injection reduces pixel correlation
    correlation_drop = max(0.0, 0.95 - overall_avg)
    stego_indication = float(np.clip(correlation_drop * 4.0, 0.0, 1.0))

    return {
        "channels": results,
        "overall_correlation": round(overall_avg, 4),
        "stego_indication_score": round(stego_indication, 4),
        "interpretation": (
            "Adjacent pixel correlation is noticeably attenuated, which can occur when independent noise or secret payload data is embedded."
            if overall_avg < 0.88
            else "High spatial continuity and adjacent correlation consistent with typical natural image gradients."
        ),
    }
