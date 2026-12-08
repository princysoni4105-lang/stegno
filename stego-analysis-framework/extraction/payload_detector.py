"""Payload quality and text validity verification."""
import math
from typing import Dict, Any, Tuple


def calculate_byte_entropy(data: bytes) -> float:
    """Computes Shannon entropy of a raw byte sequence."""
    if not data:
        return 0.0
    counts = {}
    for b in data:
        counts[b] = counts.get(b, 0) + 1
    total = len(data)
    ent = 0.0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)
    return float(ent)


def evaluate_text_payload(data: bytes, min_length: int = 4) -> Dict[str, Any]:
    """
    Evaluates whether raw extracted bytes constitute structured, readable text
    rather than random bit noise.
    """
    if len(data) < min_length:
        return {
            "is_valid_text": False,
            "text": "",
            "printable_ratio": 0.0,
            "utf8_valid": False,
            "ascii_valid": False,
            "entropy": 0.0,
            "reason": "Payload too short",
        }

    # Attempt null-termination clipping or delimiter truncation
    null_idx = data.find(b"\x00")
    candidate_data = data[:null_idx] if null_idx != -1 and null_idx >= min_length else data

    # Character validity
    printable_count = 0
    for byte_val in candidate_data:
        # Printable ASCII: 32-126, plus newline (\n=10), carriage return (\r=13), tab (\t=9)
        if 32 <= byte_val <= 126 or byte_val in (9, 10, 13):
            printable_count += 1

    printable_ratio = printable_count / len(candidate_data) if len(candidate_data) > 0 else 0.0

    utf8_valid = False
    decoded_text = ""
    try:
        decoded_text = candidate_data.decode("utf-8")
        utf8_valid = True
    except UnicodeDecodeError:
        try:
            decoded_text = candidate_data.decode("latin-1")
        except Exception:
            decoded_text = ""

    ascii_valid = False
    try:
        candidate_data.decode("ascii")
        ascii_valid = True
    except UnicodeDecodeError:
        pass

    entropy = calculate_byte_entropy(candidate_data)

    # Criteria for meaningful message:
    # High printable ratio (>= 85%), reasonable text entropy (between 2.5 and 5.5 for natural English text)
    # Random byte noise usually has entropy > 7.2 and printable ratio ~ 35-45%
    is_meaningful = printable_ratio >= 0.85 and utf8_valid and (entropy < 6.8) and (len(decoded_text.strip()) >= min_length)

    return {
        "is_valid_text": is_meaningful,
        "text": decoded_text.strip() if is_meaningful else "",
        "printable_ratio": round(printable_ratio, 4),
        "utf8_valid": utf8_valid,
        "ascii_valid": ascii_valid,
        "entropy": round(entropy, 4),
        "sample_length": len(candidate_data),
    }
