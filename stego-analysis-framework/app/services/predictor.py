"""Service wrapping deep learning inference."""
from typing import Dict, Any
from ml.predict import StegoPredictor


class PredictorService:
    def __init__(self, checkpoint_path: str = "ml/checkpoints/best_model.pth"):
        self.predictor = StegoPredictor(checkpoint_path=checkpoint_path)

    def predict(self, image_np) -> Dict[str, Any]:
        return self.predictor.predict(image_np)
