"""Inference service with patch-based steganalysis protecting native-resolution LSB residuals."""
import os
from typing import Dict, Any, List, Optional
import numpy as np

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import torch
    from torchvision import transforms
    from ml.model import StegoNet, TECHNIQUE_NAMES
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    TECHNIQUE_NAMES = ["COVER", "LSB", "PVD", "DCT", "FFT", "UNKNOWN"]


class StegoPredictor:
    """
    Patch-based StegoNet inference engine.
    Extracts native-resolution 128x128 patches across the image without interpolation,
    aggregates patch-level stego risk, and identifies localized embedding clusters.
    """
    def __init__(self, checkpoint_path: str = "ml/checkpoints/best_model.pth", patch_size: int = 128):
        self.device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        self.patch_size = patch_size
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.is_trained = False

        if HAS_TORCH:
            self.model = StegoNet(num_techniques=len(TECHNIQUE_NAMES))
            if os.path.exists(checkpoint_path):
                try:
                    state_dict = torch.load(checkpoint_path, map_location=self.device)
                    self.model.load_state_dict(state_dict)
                    self.model.to(self.device)
                    self.model.eval()
                    self.is_trained = True
                except Exception as e:
                    print(f"[StegoPredictor] Warning: Checkpoint could not be loaded: {e}")
                    self.is_trained = False
            else:
                self.model.to(self.device)
                self.model.eval()
                self.is_trained = False

    def extract_native_patches(self, img_np: np.ndarray, patch_size: int = 128, max_patches: int = 16) -> List[Dict[str, Any]]:
        """
        Extracts non-interpolated native-resolution patches from the image.
        Never resizes the image so LSB alterations remain intact.
        """
        h, w = img_np.shape[:2]
        patches = []

        if h <= patch_size and w <= patch_size:
            # Pad to patch_size without interpolation
            pad_h = max(0, patch_size - h)
            pad_w = max(0, patch_size - w)
            padded = np.pad(img_np, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)
            patches.append({
                "patch": padded,
                "x": 0,
                "y": 0,
                "w": w,
                "h": h
            })
            return patches

        # Regular grid sampling across the image
        step_y = max(patch_size // 2, (h - patch_size) // max(1, int(np.sqrt(max_patches))))
        step_x = max(patch_size // 2, (w - patch_size) // max(1, int(np.sqrt(max_patches))))

        y_coords = list(range(0, h - patch_size + 1, step_y))
        x_coords = list(range(0, w - patch_size + 1, step_x))

        # Always include corner patches
        if (h - patch_size) not in y_coords and h >= patch_size:
            y_coords.append(h - patch_size)
        if (w - patch_size) not in x_coords and w >= patch_size:
            x_coords.append(w - patch_size)

        for y in y_coords:
            for x in x_coords:
                patch = img_np[y:y + patch_size, x:x + patch_size]
                patches.append({
                    "patch": patch,
                    "x": int(x),
                    "y": int(y),
                    "w": int(patch_size),
                    "h": int(patch_size)
                })
                if len(patches) >= max_patches:
                    return patches

        return patches

    def predict(self, image_input: Any) -> Dict[str, Any]:
        """
        Executes patch-based CNN inference.
        Returns overall probability, highest risk patch, number of suspicious patches,
        and area percentage.
        """
        if isinstance(image_input, str):
            if not HAS_PIL:
                raise RuntimeError("Pillow required to open image path.")
            img = Image.open(image_input).convert("RGB")
            img_np = np.array(img, dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            img_np = image_input
            if len(img_np.shape) == 2:
                img_np = np.stack([img_np, img_np, img_np], axis=-1)
            elif img_np.shape[2] == 4:
                img_np = img_np[:, :, :3]
        elif HAS_PIL and isinstance(image_input, Image.Image):
            img_np = np.array(image_input.convert("RGB"), dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        h, w = img_np.shape[:2]
        patches_info = self.extract_native_patches(img_np, patch_size=self.patch_size, max_patches=16)

        patch_results = []
        stego_probs = []
        tech_predictions = []

        if HAS_TORCH and self.model is not None and self.is_trained:
            # Neural network patch inference
            with torch.no_grad():
                for p_info in patches_info:
                    patch = p_info["patch"]
                    tensor = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
                    tensor = tensor.unsqueeze(0).to(self.device)

                    logits_bin, logits_tech = self.model(tensor)
                    p_bin = torch.softmax(logits_bin, dim=1).cpu().numpy()[0]
                    p_tech = torch.softmax(logits_tech, dim=1).cpu().numpy()[0]

                    p_stego = float(p_bin[1])
                    t_idx = int(np.argmax(p_tech))
                    t_name = TECHNIQUE_NAMES[t_idx]

                    stego_probs.append(p_stego)
                    tech_predictions.append((t_name, float(p_tech[t_idx])))

                    patch_results.append({
                        "x": p_info["x"],
                        "y": p_info["y"],
                        "width": p_info["w"],
                        "height": p_info["h"],
                        "stego_probability": round(p_stego, 4),
                        "is_suspicious": bool(p_stego >= 0.55),
                        "technique": t_name
                    })

            # Aggregations: mean, max, and top-3 average
            stego_probs_sorted = sorted(stego_probs, reverse=True)
            top_k = min(3, len(stego_probs_sorted))
            top_k_mean = float(np.mean(stego_probs_sorted[:top_k]))
            overall_prob = float(0.60 * top_k_mean + 0.40 * np.mean(stego_probs))

            suspicious_count = sum(1 for p in patch_results if p["is_suspicious"])
            suspicious_area_pct = round((suspicious_count / max(1, len(patch_results))) * 100.0, 1)

            highest_risk_patch = max(patch_results, key=lambda p: p["stego_probability"])

            # Consensus technique
            tech_counts: Dict[str, float] = {}
            for t_name, t_conf in tech_predictions:
                if t_name != "COVER":
                    tech_counts[t_name] = tech_counts.get(t_name, 0.0) + t_conf
            consensus_tech = max(tech_counts.items(), key=lambda item: item[1])[0] if tech_counts else "LSB"

            return {
                "classification": "STEGO" if overall_prob >= 0.50 else "COVER",
                "stego_probability": round(overall_prob, 4),
                "cover_probability": round(1.0 - overall_prob, 4),
                "technique": consensus_tech if overall_prob >= 0.50 else "NONE",
                "technique_probability": round(float(np.mean([conf for t, conf in tech_predictions if t == consensus_tech])) if consensus_tech in tech_counts else 0.75, 4),
                "model_engine": "PyTorch StegoNet (SRM Filter Bank + TLU)",
                "model_status": "TRAINED MODEL READY",
                "patch_analysis": {
                    "total_patches": len(patch_results),
                    "suspicious_patches": suspicious_count,
                    "percentage_suspicious_area": suspicious_area_pct,
                    "highest_risk_patch": highest_risk_patch,
                    "patches": patch_results
                }
            }
        else:
            # Model is not trained: provide honest model status and un-interpolated local variance-normalized SRM residual
            laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
            gray = 0.299 * img_np[:, :, 0] + 0.587 * img_np[:, :, 1] + 0.114 * img_np[:, :, 2]

            patch_residuals = []
            for p_info in patches_info:
                p_gray = gray[p_info["y"]:p_info["y"] + p_info["h"], p_info["x"]:p_info["x"] + p_info["w"]]
                res_sum = 0.0
                var_sum = max(1.0, float(np.var(p_gray)))
                py_h, px_w = p_gray.shape

                # Sample residual inside patch
                for sy in range(1, py_h - 1, 4):
                    for sx in range(1, px_w - 1, 4):
                        sub = p_gray[sy - 1:sy + 2, sx - 1:sx + 2]
                        r_val = abs(np.sum(sub * laplacian))
                        res_sum += min(r_val, 3.0)

                count = max(1, ((py_h - 2) // 4) * ((px_w - 2) // 4))
                mean_res = res_sum / count
                norm_res = mean_res / np.sqrt(max(4.0, var_sum))
                logit = -2.2 + 1.2 * norm_res
                p_prob = float(1.0 / (1.0 + np.exp(-logit)))

                stego_probs.append(p_prob)
                patch_results.append({
                    "x": p_info["x"],
                    "y": p_info["y"],
                    "width": p_info["w"],
                    "height": p_info["h"],
                    "stego_probability": round(p_prob, 4),
                    "is_suspicious": bool(p_prob >= 0.55),
                    "technique": "LSB"
                })

            stego_probs_sorted = sorted(stego_probs, reverse=True)
            top_k = min(3, len(stego_probs_sorted))
            overall_prob = float(0.60 * np.mean(stego_probs_sorted[:top_k]) + 0.40 * np.mean(stego_probs))
            suspicious_count = sum(1 for p in patch_results if p["is_suspicious"])
            suspicious_area_pct = round((suspicious_count / max(1, len(patch_results))) * 100.0, 1)
            highest_risk_patch = max(patch_results, key=lambda p: p["stego_probability"])

            model_status_label = "TRAINED MODEL NOT AVAILABLE"
            if not HAS_TORCH:
                model_status_label = "MODEL NOT TRAINED (PyTorch not installed in container)"

            return {
                "classification": "STEGO" if overall_prob >= 0.50 else "COVER",
                "stego_probability": round(overall_prob, 4),
                "cover_probability": round(1.0 - overall_prob, 4),
                "technique": "LSB" if overall_prob >= 0.50 else "NONE",
                "technique_probability": round(overall_prob if overall_prob >= 0.50 else 1.0 - overall_prob, 4),
                "model_engine": "SRM Residual Heuristic (Variance Normalized)",
                "model_status": model_status_label,
                "patch_analysis": {
                    "total_patches": len(patch_results),
                    "suspicious_patches": suspicious_count,
                    "percentage_suspicious_area": suspicious_area_pct,
                    "highest_risk_patch": highest_risk_patch,
                    "patches": patch_results
                }
            }
