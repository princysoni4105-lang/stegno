"""LSB bit extraction engine supporting multiple channel layouts and protocol formats."""
import struct
from typing import Dict, Any, List, Optional
import numpy as np


def bits_to_bytes(bit_array: List[int]) -> bytes:
    """Converts a list of binary integers (0 or 1) into bytes."""
    # Truncate to multiple of 8
    length = (len(bit_array) // 8) * 8
    if length == 0:
        return b""

    byte_list = []
    for i in range(0, length, 8):
        byte_val = 0
        for bit in bit_array[i: i + 8]:
            byte_val = (byte_val << 1) | bit
        byte_list.append(byte_val)

    return bytes(byte_list)


def extract_raw_lsb_bits(image_np: np.ndarray, mode: str = "rgb", max_bits: int = 1000000) -> List[int]:
    """
    Extracts bit-0 values from image pixels according to traversal mode.
    Modes:
      - 'rgb': Sequential R -> G -> B traversal
      - 'red': Red channel only
      - 'green': Green channel only
      - 'blue': Blue channel only
    """
    bits = []

    if len(image_np.shape) == 2 or mode in ("gray", "grayscale"):
        flat = (image_np & 1).flatten()
        return flat[:max_bits].tolist()

    h, w, c = image_np.shape

    if mode == "rgb":
        # Standard sequential RGB order
        for y in range(h):
            for x in range(w):
                for ch in range(min(c, 3)):
                    bits.append(int(image_np[y, x, ch] & 1))
                    if len(bits) >= max_bits:
                        return bits
    elif mode == "red":
        flat = (image_np[:, :, 0] & 1).flatten()
        return flat[:max_bits].tolist()
    elif mode == "green":
        flat = (image_np[:, :, 1] & 1).flatten()
        return flat[:max_bits].tolist()
    elif mode == "blue":
        flat = (image_np[:, :, 2] & 1).flatten()
        return flat[:max_bits].tolist()

    return bits


def embed_lsb_message(
    image_np: np.ndarray,
    message: str,
    delimiter: str = "\x00\x00\x00\x00"
) -> np.ndarray:
    """
    Embeds a message string into the RGB LSB plane using standard sequential encoding.
    Used for generating ground-truth research evaluation samples.
    """
    stego_np = image_np.copy()
    payload_bytes = message.encode("utf-8") + delimiter.encode("utf-8")

    # Expand to bit array
    bits = []
    for b in payload_bytes:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)

    h, w, c = stego_np.shape
    total_capacity = h * w * min(c, 3)

    if len(bits) > total_capacity:
        raise ValueError(f"Payload requires {len(bits)} bits, but image capacity is {total_capacity} bits")

    bit_idx = 0
    total_bits = len(bits)

    for y in range(h):
        for x in range(w):
            for ch in range(min(c, 3)):
                if bit_idx < total_bits:
                    # Clear bit 0 and insert message bit
                    stego_np[y, x, ch] = (stego_np[y, x, ch] & ~1) | bits[bit_idx]
                    bit_idx += 1
                else:
                    return stego_np

    return stego_np
