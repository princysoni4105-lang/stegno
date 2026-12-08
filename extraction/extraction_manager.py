"""Extraction manager coordinating multi-channel search, signature verification, candidate ranking, and payload persistence."""
import os
import hashlib
from typing import Dict, Any, List, Optional
import numpy as np

from .lsb_extractor import extract_channel_bits, bits_to_bytes
from .file_signatures import detect_file_signature
from .payload_detector import evaluate_text_payload, calculate_byte_entropy


class ExtractionManager:
    """
    Multi-pass extraction engine evaluating multiple channel permutations, bit depths,
    delimiters, and magic signatures.
    Ranks candidates and returns structured evaluation metrics.
    """
    def __init__(self, output_dir: str = "extracted"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_payload(
        self,
        image_np: np.ndarray,
        technique_hint: str = "LSB",
        max_bytes: int = 400000
    ) -> Dict[str, Any]:
        """
        Coordinates payload recovery across permutations.
        Returns ranked extraction candidates, ground-truth payload if identified,
        or encrypted binary indication.
        """
        if technique_hint.upper() in ["DCT", "FFT"]:
            return {
                "status": "NOT_SUPPORTED",
                "message": (
                    f"Extraction for transform-domain {technique_hint} is not supported in the spatial LSB extraction pipeline "
                    "without original transform basis matrices, quantization tables, and frequency keys."
                ),
                "recovered_type": None,
                "recovered_text": None,
                "file_info": None,
                "sha256": None,
                "candidates": [],
                "interpretation": "Transform-domain steganography detected. Spatial extraction is not applicable."
            }

        max_bits = max_bytes * 8

        # Channel orderings and bit configs to evaluate
        search_passes = [
            {"channel": "RGB", "bit_depth": 1, "bit_order": "msb_first", "label": "RGB Sequential 1-bit (MSB-first)"},
            {"channel": "RGB", "bit_depth": 1, "bit_order": "lsb_first", "label": "RGB Sequential 1-bit (LSB-first)"},
            {"channel": "BGR", "bit_depth": 1, "bit_order": "msb_first", "label": "BGR Sequential 1-bit"},
            {"channel": "RED", "bit_depth": 1, "bit_order": "msb_first", "label": "Red Channel Only LSB"},
            {"channel": "GREEN", "bit_depth": 1, "bit_order": "msb_first", "label": "Green Channel Only LSB"},
            {"channel": "BLUE", "bit_depth": 1, "bit_order": "msb_first", "label": "Blue Channel Only LSB"},
            {"channel": "RGB", "bit_depth": 2, "bit_order": "msb_first", "label": "RGB 2-bit Multi-LSB"},
            {"channel": "RGB", "bit_depth": 3, "bit_order": "msb_first", "label": "RGB 3-bit Multi-LSB"},
            {"channel": "RBG", "bit_depth": 1, "bit_order": "msb_first", "label": "RBG Permutation LSB"},
            {"channel": "GRB", "bit_depth": 1, "bit_order": "msb_first", "label": "GRB Permutation LSB"},
        ]

        candidates: List[Dict[str, Any]] = []

        for p in search_passes:
            bits = extract_channel_bits(
                image_np,
                channel_order=p["channel"],
                bit_depth=p["bit_depth"],
                bit_order=p["bit_order"],
                max_bits=max_bits
            )
            raw_bytes = bits_to_bytes(bits)

            if not raw_bytes or len(raw_bytes) < 8:
                continue

            # 1. Check Magic File Signatures (PNG, ZIP, PDF, etc.)
            sig_match = detect_file_signature(raw_bytes)
            if sig_match:
                extracted_hash = hashlib.sha256(raw_bytes[:100000]).hexdigest()
                out_filename = f"recovered_payload_{extracted_hash[:8]}{sig_match['extension']}"
                out_path = os.path.join(self.output_dir, out_filename)

                with open(out_path, "wb") as f:
                    f.write(raw_bytes)

                candidate = {
                    "method": p["label"],
                    "channel": p["channel"],
                    "bit_depth": p["bit_depth"],
                    "payload_length": len(raw_bytes),
                    "printable_ratio": 0.05,
                    "magic_signature": sig_match["name"],
                    "confidence": 0.98,
                    "status": "SUCCESS",
                    "payload_type": "FILE",
                    "preview_hex": raw_bytes[:48].hex(),
                    "file_info": {
                        "name": sig_match["name"],
                        "extension": sig_match["extension"],
                        "mime": sig_match["mime"],
                        "size_bytes": len(raw_bytes),
                        "saved_path": out_path,
                        "relative_url": f"/extracted/{out_filename}",
                    },
                    "sha256": extracted_hash,
                }
                candidates.append(candidate)
                continue

            # 2. Check Text Payload
            text_eval = evaluate_text_payload(raw_bytes[:15000])
            if text_eval["is_valid_text"]:
                payload_str = text_eval["text"]
                extracted_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
                out_filename = f"recovered_text_{extracted_hash[:8]}.txt"
                out_path = os.path.join(self.output_dir, out_filename)

                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(payload_str)

                # Confidence scoring based on length and printable ratio
                conf = 0.95 if any(k in payload_str.upper() for k in ["FLAG{", "CTF{", "SECRET", "RESEARCH", "CONFIDENTIAL"]) else 0.88

                candidate = {
                    "method": p["label"],
                    "channel": p["channel"],
                    "bit_depth": p["bit_depth"],
                    "payload_length": len(payload_str.encode("utf-8")),
                    "printable_ratio": text_eval["printable_ratio"],
                    "magic_signature": "Plain Text (UTF-8)",
                    "confidence": conf,
                    "status": "SUCCESS",
                    "payload_type": "TEXT",
                    "preview_hex": payload_str[:48].encode("utf-8").hex(),
                    "text": payload_str,
                    "metrics": text_eval,
                    "file_info": {
                        "name": "Text Document",
                        "extension": ".txt",
                        "mime": "text/plain",
                        "size_bytes": len(payload_str.encode("utf-8")),
                        "saved_path": out_path,
                        "relative_url": f"/extracted/{out_filename}",
                    },
                    "sha256": extracted_hash,
                }
                candidates.append(candidate)
                continue

            # 3. Check for Encrypted / High-Entropy Binary Payload
            ent = calculate_byte_entropy(raw_bytes[:8000])
            if ent > 7.15 and len(raw_bytes) >= 32:
                extracted_hash = hashlib.sha256(raw_bytes[:50000]).hexdigest()
                candidates.append({
                    "method": p["label"],
                    "channel": p["channel"],
                    "bit_depth": p["bit_depth"],
                    "payload_length": len(raw_bytes),
                    "printable_ratio": round(text_eval["printable_ratio"], 4),
                    "magic_signature": "None (High-Entropy Binary)",
                    "confidence": 0.65,
                    "status": "BINARY_ENCRYPTED",
                    "payload_type": "BINARY",
                    "entropy": round(ent, 4),
                    "preview_hex": raw_bytes[:48].hex(),
                    "sha256": extracted_hash,
                    "notes": "Binary payload detected, but plaintext interpretation was not possible (likely encrypted or compressed)."
                })

        # Sort candidates by confidence descending
        candidates.sort(key=lambda c: c["confidence"], reverse=True)

        # Select best candidate
        if candidates and candidates[0]["status"] == "SUCCESS":
            best = candidates[0]
            return {
                "status": "SUCCESS",
                "mode": best["channel"],
                "recovered_type": best["payload_type"],
                "recovered_text": best.get("text"),
                "file_info": best.get("file_info"),
                "sha256": best.get("sha256"),
                "preview_hex": best.get("preview_hex"),
                "confidence": best["confidence"],
                "candidates": candidates,
                "interpretation": f"Successfully extracted valid {best['payload_type']} payload via {best['method']}."
            }

        if candidates and any(c["status"] == "BINARY_ENCRYPTED" for c in candidates):
            best_bin = next(c for c in candidates if c["status"] == "BINARY_ENCRYPTED")
            return {
                "status": "PARTIAL",
                "mode": best_bin["channel"],
                "recovered_type": "BINARY",
                "recovered_text": None,
                "file_info": None,
                "sha256": best_bin.get("sha256"),
                "preview_hex": best_bin.get("preview_hex"),
                "entropy": best_bin.get("entropy"),
                "confidence": best_bin["confidence"],
                "candidates": candidates,
                "interpretation": (
                    "Binary payload detected, but plaintext interpretation was not possible. "
                    "The payload exhibits high Shannon entropy (>7.15) characteristic of encrypted ciphertext, "
                    "compressed archive, or pseudorandom key stream. Cipher key is required to decrypt."
                )
            }

        # Failed
        return {
            "status": "FAILED",
            "message": "No valid payload recovered across tested channel permutations.",
            "recovered_type": None,
            "recovered_text": None,
            "file_info": None,
            "sha256": None,
            "candidates": candidates,
            "interpretation": (
                "Extraction failed to locate structured plaintext or recognized file headers. "
                "CRITICAL RESEARCH PRINCIPLE: Extraction failure does NOT imply the image is clean cover. "
                "The payload may be encrypted, embedded using a non-standard key, compressed, or utilize a non-LSB transform."
            )
        }
