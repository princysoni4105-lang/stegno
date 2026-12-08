"""Extraction manager coordinating multi-channel search, signature verification, and payload persistence."""
import os
import hashlib
from typing import Dict, Any, Optional
import numpy as np

from .lsb_extractor import extract_raw_lsb_bits, bits_to_bytes
from .file_signatures import detect_file_signature
from .payload_detector import evaluate_text_payload


class ExtractionManager:
    def __init__(self, output_dir: str = "extracted"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_payload(
        self,
        image_np: np.ndarray,
        technique_hint: str = "LSB",
        max_bytes: int = 500000
    ) -> Dict[str, Any]:
        """
        Coordinates payload recovery attempts across multiple channels and formats.
        """
        max_bits = max_bytes * 8
        modes = ["rgb", "red", "green", "blue"]

        # If detected technique is not LSB-compatible, extraction is not supported
        if technique_hint.upper() in ["DCT", "FFT"]:
            return {
                "status": "NOT_SUPPORTED",
                "message": f"Extraction for transform-domain {technique_hint} is not supported in the spatial LSB extraction pipeline without original transform basis matrices and quantization tables.",
                "recovered_type": None,
                "recovered_text": None,
                "file_info": None,
                "sha256": None,
            }

        # Try extraction across modes
        for mode in modes:
            bits = extract_raw_lsb_bits(image_np, mode=mode, max_bits=max_bits)
            raw_bytes = bits_to_bytes(bits)

            if not raw_bytes or len(raw_bytes) < 8:
                continue

            # 1. Check for recognized file signature (PNG, ZIP, PDF, etc.)
            sig_match = detect_file_signature(raw_bytes)
            if sig_match:
                extracted_hash = hashlib.sha256(raw_bytes[:100000]).hexdigest()
                out_filename = f"recovered_payload_{extracted_hash[:8]}{sig_match['extension']}"
                out_path = os.path.join(self.output_dir, out_filename)

                # Persist extracted binary without execution permissions
                with open(out_path, "wb") as f:
                    f.write(raw_bytes)

                return {
                    "status": "SUCCESS",
                    "mode": mode,
                    "recovered_type": "FILE",
                    "file_info": {
                        "name": sig_match["name"],
                        "extension": sig_match["extension"],
                        "mime": sig_match["mime"],
                        "size_bytes": len(raw_bytes),
                        "saved_path": out_path,
                        "relative_url": f"/extracted/{out_filename}",
                    },
                    "recovered_text": None,
                    "sha256": extracted_hash,
                    "preview_hex": raw_bytes[:64].hex(),
                    "interpretation": f"Successfully identified and extracted embedded {sig_match['name']} file from {mode.upper()} LSB plane.",
                }

            # 2. Check for human-readable text payload
            text_eval = evaluate_text_payload(raw_bytes[:10000])
            if text_eval["is_valid_text"]:
                payload_str = text_eval["text"]
                extracted_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
                out_filename = f"recovered_text_{extracted_hash[:8]}.txt"
                out_path = os.path.join(self.output_dir, out_filename)

                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(payload_str)

                return {
                    "status": "SUCCESS",
                    "mode": mode,
                    "recovered_type": "TEXT",
                    "recovered_text": payload_str,
                    "file_info": {
                        "name": "Text Document",
                        "extension": ".txt",
                        "mime": "text/plain",
                        "size_bytes": len(payload_str.encode("utf-8")),
                        "saved_path": out_path,
                        "relative_url": f"/extracted/{out_filename}",
                    },
                    "sha256": extracted_hash,
                    "preview_hex": payload_str[:64].encode("utf-8").hex(),
                    "metrics": text_eval,
                    "interpretation": f"Successfully extracted valid UTF-8 text message from {mode.upper()} LSB stream.",
                }

        # 3. Extraction failed to find meaningful structured payload
        return {
            "status": "FAILED",
            "message": "No valid payload recovered using supported extraction methods.",
            "recovered_type": None,
            "recovered_text": None,
            "file_info": None,
            "sha256": None,
            "interpretation": (
                "The extracted bitstream did not match standard file signatures or high-confidence text distributions. "
                "Possible reasons: the image is an unaltered cover image, the steganographic payload is encrypted with an unknown cipher key, "
                "or the embedding follows a non-sequential / non-LSB algorithm."
            ),
        }
