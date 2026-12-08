"""Standalone inference service for image steganography prediction."""
import os
from typing import Dict, Any, Optional
import numpy as np
from PIL import Image

try:
    import torch
    from torchvision import transforms
    from ml.model import StegoNet
    from ml.dataset import TECHNIQUE_NAMES
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    TECHNIQUE_NAMES = ["LSB", "PVD", "DCT", "FFT", "UNKNOWN"]


class StegoPredictor:
    def __init__(self, checkpoint_path: str = "ml/checkpoints/best_model.pth"):
        self.device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        self.model = None
        self.transform = None

        if HAS_TORCH:
            self.transform = transforms.Compose([
                transforms.CenterCrop((128, 128)),
                transforms.ToTensor(),
            ])
            self.model = StegoNet(num_techniques=len(TECHNIQUE_NAMES))
            if os.path.exists(checkpoint_path):
                try:
                    self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                    self.model.to(self.device)
                    self.model.eval()
                except Exception as e:
                    print(f"[StegoPredictor] Warning loading weights: {e}")
            else:
                self.model.to(self.device)
                self.model.eval()

    def predict(self, image_input: Any) -> Dict[str, Any]:
        """
        Runs CNN inference on an image path, PIL Image, or NumPy array.
        Returns binary classification, stego probability, technique prediction, and technique probability.
        """
        if isinstance(image_input, str):
            img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            img = Image.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            img = image_input.convert("RGB")
        else:
            raise ValueError("Unsupported image input type")

        if HAS_TORCH and self.model is not None:
            w, h = img.size
            if w < 128 or h < 128:
                pad_w = max(0, 128 - w)
                pad_h = max(0, 128 - h)
                img = transforms.functional.pad(img, (0, 0, pad_w, pad_h), fill=0)

            tensor = self.transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits_bin, logits_tech = self.model(tensor)
                probs_bin = torch.softmax(logits_bin, dim=1).cpu().numpy()[0]
                probs_tech = torch.softmax(logits_tech, dim=1).cpu().numpy()[0]

            stego_prob = float(probs_bin[1])
            is_stego = stego_prob >= 0.50
            classification = "STEGO" if is_stego else "COVER"

            tech_idx = int(np.argmax(probs_tech))
            tech_name = TECHNIQUE_NAMES[tech_idx] if is_stego else "NONE"
            tech_prob = float(probs_tech[tech_idx]) if is_stego else float(probs_bin[0])

            return {
                "classification": classification,
                "stego_probability": round(stego_prob, 4),
                "cover_probability": round(float(probs_bin[0]), 4),
                "technique": tech_name,
                "technique_probability": round(tech_prob, 4),
                "model_engine": "PyTorch StegoNet (SRM Filter Bank + TLU)",
            }
        else:
            arr = np.array(img, dtype=float)
            kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            
            h, w = gray.shape
            residuals = []
            variances = []
            step = max(4, min(h, w) // 32)
            
            for y in range(1, h - 1, step):
                for x in range(1, w - 1, step):
                    patch = gray[y-1:y+2, x-1:x+2]
                    res = abs(np.sum(patch * kernel))
                    tlu_res = min(res, 3.0)
                    var = np.var(patch)
                    residuals.append(tlu_res)
                    variances.append(var)

            mean_res = float(np.mean(residuals)) if residuals else 0.0
            mean_var = float(np.mean(variances)) if variances else 1.0

            norm_res = mean_res / np.sqrt(max(4.0, mean_var))

            logit = -2.2 + 1.2 * norm_res
            stego_prob = float(1.0 / (1.0 + np.exp(-logit)))
            is_stego = stego_prob >= 0.50

            return {
                "classification": "STEGO" if is_stego else "COVER",
                "stego_probability": round(stego_prob, 4),
                "cover_probability": round(1.0 - stego_prob, 4),
                "technique": "LSB" if is_stego else "NONE",
                "technique_probability": round(stego_prob if is_stego else 1.0 - stego_prob, 4),
                "model_engine": "SRM Residual Heuristic (Variance Normalized)",
            }
