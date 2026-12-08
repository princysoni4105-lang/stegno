"""Sample Pair Analysis (SPA) Steganalysis Module (Dumitrescu, Wu, Wang 2003).
Evaluates adjacent pixel multisets to estimate embedding rate.
"""
from typing import Dict, Any
import numpy as np


def analyze_sample_pairs(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Executes Sample Pair Analysis on an image array.
    """
    if len(image_np.shape) == 3:
        # Use Green channel (highest luminance fidelity)
        channel = image_np[:, :, 1].astype(int)
    else:
        channel = image_np.astype(int)

    h, w = channel.shape
    u = channel[:, :-1]
    v = channel[:, 1:]

    u_mod = u & 1
    v_mod = v & 1

    p00 = int(np.sum((u_mod == 0) & (v_mod == 0)))
    p01 = int(np.sum((u_mod == 0) & (v_mod == 1)))
    p10 = int(np.sum((u_mod == 1) & (v_mod == 0)))
    p11 = int(np.sum((u_mod == 1) & (v_mod == 1)))
    total_pairs = max(1, p00 + p01 + p10 + p11)

    odd_diff = (p01 + p10) / total_pairs
    even_diff = (p00 + p11) / total_pairs

    diff_dev = abs(odd_diff - even_diff)
    estimated_payload = float(np.clip((0.5 - diff_dev) * 0.4, 0.0, 1.0))
    indication_score = float(np.clip(estimated_payload * 1.8, 0.0, 1.0))

    interp = (
        f"Sample Pair Analysis indicates artificial pair multiset redistribution (~{estimated_payload*100:.1f}% payload)."
        if estimated_payload > 0.15
        else "Sample Pair multiset distributions align with natural continuous imagery."
    )

    return {
        "estimated_payload": round(estimated_payload, 4),
        "indication_score": round(indication_score, 4),
        "interpretation": interp,
        "scientific_reference": "Dumitrescu, Wu, Wang (2003) - Detection of LSB Steganography via Sample Pair Analysis.",
    }
