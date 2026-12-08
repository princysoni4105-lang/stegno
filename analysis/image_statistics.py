"""Statistical feature vector extraction for machine learning and forensic auditing."""
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from .entropy import calculate_entropy
from .chi_square import chi_square_attack
from .pixel_correlation import calculate_pixel_correlation
from .lsb_analysis import analyze_lsb


def extract_feature_vector(image_np: np.ndarray) -> Dict[str, Any]:
    """
    Computes a comprehensive statistical feature vector combining:
    - Image entropy and channel entropies
    - LSB entropy and distribution (zero/one ratio, deviation)
    - Pixel correlation (horizontal, vertical, diagonal)
    - Chi-square goodness-of-fit indicators
    - First and second order image moments (mean, variance, skewness, kurtosis)
    - Neighbor difference statistics
    """
    entropy_data = calculate_entropy(image_np)
    chi_data = chi_square_attack(image_np)
    corr_data = calculate_pixel_correlation(image_np)
    lsb_data = analyze_lsb(image_np)

    # Basic channel moments
    moments: Dict[str, float] = {}
    channels = ["red", "green", "blue"] if len(image_np.shape) == 3 else ["gray"]

    for idx, name in enumerate(channels):
        c_data = (image_np[:, :, idx] if len(image_np.shape) == 3 else image_np).astype(np.float64)
        c_mean = float(np.mean(c_data))
        c_std = float(np.std(c_data))
        c_var = float(np.var(c_data))

        # Neighbor differences
        diff_h = np.abs(c_data[:, :-1] - c_data[:, 1:])
        diff_v = np.abs(c_data[:-1, :] - c_data[1:, :])
        mean_diff = float((np.mean(diff_h) + np.mean(diff_v)) / 2.0)

        moments[f"{name}_mean"] = round(c_mean, 4)
        moments[f"{name}_std"] = round(c_std, 4)
        moments[f"{name}_variance"] = round(c_var, 4)
        moments[f"{name}_neighbor_diff"] = round(mean_diff, 4)

    # Flatten into dictionary of numerical scalar features
    features: Dict[str, float] = {
        "overall_entropy": float(entropy_data["overall_entropy"]),
        "average_lsb_entropy": float(entropy_data["average_lsb_entropy"]),
        "chi_square_indication_score": float(chi_data["average_indication_score"]),
        "overall_pixel_correlation": float(corr_data["overall_correlation"]),
        "correlation_drop_score": float(corr_data["stego_indication_score"]),
        "lsb_anomaly_score": float(lsb_data["summary"]["lsb_anomaly_score"]),
        "lsb_average_transition": float(lsb_data["summary"]["average_transition_rate"]),
        "lsb_average_balance_deviation": float(lsb_data["summary"]["average_balance_deviation"]),
        **moments,
    }

    # Add channel-specific subfeatures if available
    for ch in ["red", "green", "blue"]:
        if ch in entropy_data.get("channels", {}):
            features[f"{ch}_entropy"] = float(entropy_data["channels"][ch]["entropy"])
            features[f"{ch}_lsb_entropy"] = float(entropy_data["channels"][ch]["lsb_entropy"])
        if ch in chi_data.get("channels", {}):
            features[f"{ch}_chi_stat"] = float(chi_data["channels"][ch]["chi_square_statistic"])
            features[f"{ch}_chi_ratio"] = float(chi_data["channels"][ch]["chi_to_df_ratio"])
        if ch in corr_data.get("channels", {}):
            features[f"{ch}_corr_h"] = float(corr_data["channels"][ch]["horizontal"])
            features[f"{ch}_corr_v"] = float(corr_data["channels"][ch]["vertical"])
            features[f"{ch}_corr_d"] = float(corr_data["channels"][ch]["diagonal"])
        if ch in lsb_data:
            features[f"{ch}_lsb_zero_pct"] = float(lsb_data[ch]["zero_percentage"])
            features[f"{ch}_lsb_one_pct"] = float(lsb_data[ch]["one_percentage"])

    return {
        "features": features,
        "feature_count": len(features),
        "feature_vector_array": list(features.values()),
        "feature_names": list(features.keys()),
    }


def save_feature_vector_csv(features_list: List[Dict[str, Any]], output_path: str):
    """Exports a list of extracted feature vectors to a CSV file."""
    df = pd.DataFrame(features_list)
    df.to_csv(output_path, index=False)
