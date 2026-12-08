"""Service orchestrating image preprocessing, bit-plane decomposition, and statistical analysis."""
import os
import numpy as np
from PIL import Image
from typing import Dict, Any

from analysis.metadata import extract_metadata
from analysis.entropy import calculate_entropy
from analysis.chi_square import chi_square_attack
from analysis.pixel_correlation import calculate_pixel_correlation
from analysis.lsb_analysis import analyze_lsb
from analysis.rs_analysis import analyze_rs
from analysis.sample_pair import analyze_sample_pairs
from analysis.bitplane_analysis import analyze_bitplanes
from analysis.image_statistics import extract_feature_vector


class ImageAnalyzerService:
    def __init__(self, bitplane_dir: str = "results/bitplanes"):
        self.bitplane_dir = bitplane_dir
        os.makedirs(self.bitplane_dir, exist_ok=True)

    def analyze_image(self, filepath: str) -> Dict[str, Any]:
        """
        Runs comprehensive traditional forensic analysis on an uploaded image.
        """
        # 1. Metadata analysis
        metadata = extract_metadata(filepath)

        # 2. Image Loading & Preprocessing (un-interpolated)
        pil_img = Image.open(filepath).convert("RGB")
        image_np = np.array(pil_img, dtype=np.uint8)

        base_id = metadata["sha256"][:8]

        # 3. Bit-plane decomposition
        bitplane_results = analyze_bitplanes(
            image_np,
            output_dir=self.bitplane_dir,
            image_prefix=base_id
        )

        # 4. LSB analysis
        lsb_results = analyze_lsb(image_np)

        # 5. Shannon entropy analysis
        entropy_results = calculate_entropy(image_np)

        # 6. Chi-Square goodness-of-fit (PoVs attack)
        chi_square_results = chi_square_attack(image_np)

        # 7. Regular/Singular (RS) Steganalysis (Fridrich et al.)
        rs_results = analyze_rs(image_np)

        # 8. Sample Pair Analysis (SPA) (Dumitrescu et al.)
        spa_results = analyze_sample_pairs(image_np)

        # 9. Pixel correlation analysis
        correlation_results = calculate_pixel_correlation(image_np)

        # 10. Unified feature vector
        feature_vector = extract_feature_vector(image_np)
        feature_vector["rs_estimated_payload"] = rs_results["average_estimated_payload"]
        feature_vector["spa_estimated_payload"] = spa_results["estimated_payload"]

        return {
            "image": {
                "filename": metadata["filename"],
                "format": metadata["format"],
                "dimensions": metadata["dimensions"],
                "width": metadata["width"],
                "height": metadata["height"],
                "channels": metadata["channels"],
                "color_mode": metadata["color_mode"],
                "size_formatted": metadata["file_size_formatted"],
                "sha256": metadata["sha256"],
            },
            "metadata": metadata,
            "traditional_analysis": {
                "lsb": lsb_results,
                "entropy": entropy_results,
                "chi_square": chi_square_results,
                "rs": rs_results,
                "sample_pair": spa_results,
                "pixel_correlation": correlation_results,
                "feature_vector": feature_vector,
            },
            "bitplanes": bitplane_results,
            "image_np": image_np,
        }
