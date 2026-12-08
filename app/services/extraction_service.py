"""Service managing payload extraction and forensics."""
from typing import Dict, Any
import numpy as np
from extraction.extraction_manager import ExtractionManager


class ExtractionService:
    def __init__(self, output_dir: str = "extracted"):
        self.manager = ExtractionManager(output_dir=output_dir)

    def extract(self, image_np: np.ndarray, technique_hint: str = "LSB") -> Dict[str, Any]:
        return self.manager.extract_payload(image_np, technique_hint=technique_hint)
