"""LSB bit extraction engine supporting multiple channels, bit depths, and channel orders."""
import struct
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


def bits_to_bytes(bit_array: List[int]) -> bytes:
    """Converts a list of binary integers (0 or 1) into bytes."""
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


def extract_channel_bits(
    image_np: np.ndarray,
    channel_order: str = "RGB",
    bit_depth: int = 1,
    bit_order: str = "msb_first",
    max_bits: int = 1000000
) -> List[int]:
    """
    Extracts LSB bits across specified channel ordering, bit depth, and bit orientation.
    Channel orders:
      - 'RGB', 'BGR', 'RBG', 'GRB', 'GBR', 'BRG'
      - 'RED', 'GREEN', 'BLUE', 'ALPHA'
    Bit depths: 1, 2, 3 bits per channel.
    Bit orders: 'msb_first', 'lsb_first'.
    """
    bits: List[int] = []
    h, w = image_np.shape[:2]
    c = image_np.shape[2] if len(image_np.shape) == 3 else 1

    channel_map = {
        "RGB": [0, 1, 2],
        "BGR": [2, 1, 0],
        "RBG": [0, 2, 1],
        "GRB": [1, 0, 2],
        "GBR": [1, 2, 0],
        "BRG": [2, 0, 1],
        "RED": [0],
        "GREEN": [1],
        "BLUE": [2],
        "ALPHA": [3] if c >= 4 else [0],
    }

    ch_indices = channel_map.get(channel_order.upper(), [0, 1, 2])
    valid_indices = [idx for idx in ch_indices if idx < c]

    if not valid_indices:
        valid_indices = [0]

    for y in range(h):
        for x in range(w):
            for ch in valid_indices:
                val = int(image_np[y, x, ch] if c > 1 else image_np[y, x])
                for b_pos in range(bit_depth):
                    bit = (val >> b_pos) & 1
                    bits.append(bit)
                    if len(bits) >= max_bits:
                        return bits

    if bit_order == "lsb_first":
        # Group into bytes and reverse bit order within byte
        reordered = []
        for i in range(0, len(bits) - 7, 8):
            reordered.extend(bits[i:i + 8][::-1])
        return reordered

    return bits


def extract_raw_lsb_bits(image_np: np.ndarray, mode: str = "rgb", max_bits: int = 1000000) -> List[int]:
    """Backward-compatible extraction wrapper."""
    mode_upper = mode.upper()
    return extract_channel_bits(image_np, channel_order=mode_upper, bit_depth=1, max_bits=max_bits)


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

    bits = []
    for b in payload_bytes:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)

    h, w, c = stego_np.shape
    total_capacity = h * w * min(c, 3)

    if len(bits) > total_capacity:
        raise ValueError(f"Payload requires {len(bits)} bits, but capacity is {total_capacity} bits")

    bit_idx = 0
    total_bits = len(bits)

    for y in range(h):
        for x in range(w):
            for ch in range(min(c, 3)):
                if bit_idx < total_bits:
                    stego_np[y, x, ch] = (stego_np[y, x, ch] & ~1) | bits[bit_idx]
                    bit_idx += 1
                else:
                    return stego_np

    return stego_np
