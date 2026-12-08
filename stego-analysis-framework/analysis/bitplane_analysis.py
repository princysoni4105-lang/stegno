"""Bit-plane slicing and visual decomposition module."""
import os
import numpy as np
from PIL import Image
from typing import Dict, Any, List


def extract_bitplane(channel: np.ndarray, bit_index: int) -> np.ndarray:
    """
    Extracts the bit at bit_index (0 = LSB, 7 = MSB) as a binary image (0 or 255).
    """
    bit_plane = (channel >> bit_index) & 1
    return (bit_plane * 255).astype(np.uint8)


def evaluate_bitplane_randomness(binary_img: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates noise density, entropy, and spatial randomness of a single bitplane.
    """
    h, w = binary_img.shape
    total_pixels = h * w
    ones_count = int(np.count_nonzero(binary_img == 255))
    one_ratio = ones_count / total_pixels if total_pixels > 0 else 0.0

    # Horizontal transition density
    diff = np.abs((binary_img[:, :-1] / 255).astype(int) - (binary_img[:, 1:] / 255).astype(int))
    transition_density = float(np.mean(diff))

    # In pure noise, one_ratio ~ 0.5 and transition_density ~ 0.5
    noise_score = 1.0 - (abs(0.5 - one_ratio) * 2.0)
    noise_score = float(np.clip(noise_score * (transition_density / 0.5), 0.0, 1.0))

    return {
        "one_ratio": round(one_ratio, 4),
        "transition_density": round(transition_density, 4),
        "noise_score": round(noise_score, 4),
        "is_noisy": noise_score > 0.85,
    }


def analyze_bitplanes(
    image_np: np.ndarray,
    output_dir: str = "results/bitplanes",
    image_prefix: str = "sample"
) -> Dict[str, Any]:
    """
    Performs complete 8-bit decomposition across RGB channels (24 planes total).
    Saves visual images to output_dir and returns structured forensic analysis.
    """
    os.makedirs(output_dir, exist_ok=True)

    planes_data: Dict[str, List[Dict[str, Any]]] = {}
    suspicious_patterns: List[str] = []
    channels = ["red", "green", "blue"] if len(image_np.shape) == 3 else ["gray"]

    for c_idx, ch_name in enumerate(channels):
        channel_data = image_np[:, :, c_idx] if len(image_np.shape) == 3 else image_np
        planes_data[ch_name] = []

        for bit in range(8):
            plane_img_np = extract_bitplane(channel_data, bit)
            metrics = evaluate_bitplane_randomness(plane_img_np)

            # Save plane image
            filename = f"{image_prefix}_{ch_name}_bit{bit}.png"
            file_path = os.path.join(output_dir, filename)
            Image.fromarray(plane_img_np).save(file_path, format="PNG")

            # Check for anomalies:
            # Bit 0 is naturally noisy; but Bit 1, 2, or 3 showing high random noise or
            # Bit 0 having unnatural rectangular boundaries or sudden transitions
            pattern_note = "Normal structural continuity"
            if bit == 0 and metrics["noise_score"] > 0.95:
                pattern_note = "High random noise signature in LSB (frequently observed in pseudorandom/encrypted stego)"
            elif bit in [1, 2] and metrics["is_noisy"]:
                pattern_note = f"Elevated noise in higher bit plane (Bit {bit}), possible multi-bit LSB or PVD embedding"
                suspicious_patterns.append(f"{ch_name.upper()} channel bit {bit} shows abnormal noise ({metrics['noise_score']})")

            plane_info = {
                "bit": bit,
                "plane_name": f"Bit {bit} ({'LSB' if bit == 0 else ('MSB' if bit == 7 else f'Bit {bit}')})",
                "channel": ch_name,
                "file_path": file_path,
                "relative_url": f"/results/bitplanes/{filename}",
                "metrics": metrics,
                "interpretation": pattern_note,
            }
            planes_data[ch_name].append(plane_info)

    return {
        "analyzed_planes_count": len(channels) * 8,
        "channels": planes_data,
        "suspicious_patterns": suspicious_patterns,
        "has_suspicious_patterns": len(suspicious_patterns) > 0,
        "forensic_guidance": (
            "Bit-plane analysis visualizes individual bit significance from Bit 0 (Least Significant Bit) to Bit 7 (Most Significant Bit). "
            "In natural images, higher bit planes (Bits 3-7) display recognizable scene structure and contours, while Bit 0 often exhibits subtle camera sensor noise. "
            "Important scientific rule: Unusual visual patterns or noisy bit planes alone DO NOT constitute proof of steganography, as sensor ISO noise, texture complexity, and JPEG artifacts can also disrupt bit planes."
        ),
    }
