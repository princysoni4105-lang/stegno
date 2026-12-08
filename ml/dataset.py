"""Dataset pipeline, source-level splitting, and reproducible benchmark generation.

Enforces:
1. Strict source-level grouping (70% train / 15% val / 15% test) to prevent data leakage.
2. Controlled steganography algorithms:
   - LSB (0.05, 0.10, 0.20, 0.40 bpp)
   - PVD (Wu & Tsai Pixel Value Differencing)
   - DCT (8x8 block Discrete Cosine Transform medium-frequency embedding)
   - FFT (Frequency domain annular band perturbation)
3. Native-resolution 128x128 cropping without interpolation to protect LSB residuals.
4. Complete manifest dataset_manifest.csv with all audit metadata.
"""
import os
import random
import math
from typing import Tuple, List, Dict, Any, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    Dataset = object

TECHNIQUE_MAP = {
    "COVER": 0,
    "LSB": 1,
    "PVD": 2,
    "DCT": 3,
    "FFT": 4,
    "UNKNOWN": 5
}

TECHNIQUE_NAMES = ["COVER", "LSB", "PVD", "DCT", "FFT", "UNKNOWN"]


# ==============================================================================
# 1. 8x8 Block DCT-II and IDCT Implementation (No external scipy required)
# ==============================================================================
def _get_dct_basis_8x8():
    """Constructs orthonormal 8x8 DCT-II transformation matrix."""
    if not HAS_NUMPY:
        return None
    c = np.zeros((8, 8), dtype=float)
    for u in range(8):
        alpha = 1.0 / np.sqrt(8.0) if u == 0 else np.sqrt(2.0 / 8.0)
        for x in range(8):
            c[u, x] = alpha * np.cos(((2.0 * x + 1.0) * u * np.pi) / 16.0)
    return c


_DCT_C = _get_dct_basis_8x8() if HAS_NUMPY else None


def embed_dct_stego(img_arr: Any, payload_bits: List[int]) -> Any:
    """
    Realistic 8x8 block DCT steganography.
    Transforms each 8x8 block, modifies medium-frequency AC coefficients (coordinates (1,2), (2,1), (2,2)),
    and performs inverse DCT. Does NOT add artificial visible Gaussian noise.
    """
    if not HAS_NUMPY or _DCT_C is None:
        return img_arr

    h, w, ch = img_arr.shape
    out = img_arr.copy().astype(float)
    bit_idx = 0
    total_bits = len(payload_bits)

    # Coordinates of medium-frequency AC coefficients
    embed_coords = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3)]

    for c in range(min(ch, 3)):
        for y in range(0, h - 7, 8):
            for x in range(0, w - 7, 8):
                if bit_idx >= total_bits:
                    break
                block = out[y:y+8, x:x+8, c] - 128.0
                dct_block = _DCT_C @ block @ _DCT_C.T

                for cy, cx in embed_coords:
                    if bit_idx >= total_bits:
                        break
                    val = dct_block[cy, cx]
                    target_bit = payload_bits[bit_idx]
                    int_val = int(round(val))
                    # Adjust coefficient LSB
                    if (int_val & 1) != target_bit:
                        if val >= 0:
                            int_val += 1
                        else:
                            int_val -= 1
                    dct_block[cy, cx] = float(int_val)
                    bit_idx += 1

                idct_block = (_DCT_C.T @ dct_block @ _DCT_C) + 128.0
                out[y:y+8, x:x+8, c] = idct_block
            if bit_idx >= total_bits:
                break
        if bit_idx >= total_bits:
            break

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ==============================================================================
# 2. PVD Steganography (Wu & Tsai Pixel Value Differencing)
# ==============================================================================
PVD_RANGES = [
    (0, 7),
    (8, 15),
    (16, 31),
    (32, 63),
    (64, 127),
    (128, 255)
]


def embed_pvd_stego(img_arr: Any, payload_bits: List[int]) -> Any:
    """
    Standard Wu & Tsai Pixel Value Differencing algorithm.
    Processes non-overlapping adjacent pixel pairs (p_i, p_{i+1}).
    Embeds more bits in high-contrast edge regions and fewer in smooth regions.
    """
    if not HAS_NUMPY:
        return img_arr

    h, w, ch = img_arr.shape
    out = img_arr.copy().astype(int)
    bit_idx = 0
    total_bits = len(payload_bits)

    for c in range(min(ch, 3)):
        for y in range(h):
            for x in range(0, w - 1, 2):
                if bit_idx >= total_bits:
                    break
                p1 = out[y, x, c]
                p2 = out[y, x + 1, c]
                d = abs(p1 - p2)

                # Find range interval
                interval_lower, interval_upper = 0, 7
                for (l, u) in PVD_RANGES:
                    if l <= d <= u:
                        interval_lower, interval_upper = l, u
                        break

                width = interval_upper - interval_lower + 1
                m = int(math.floor(math.log2(width)))
                if m <= 0:
                    continue

                if bit_idx + m <= total_bits:
                    chunk = payload_bits[bit_idx:bit_idx + m]
                    val = 0
                    for bit in chunk:
                        val = (val << 1) | bit
                    bit_idx += m
                else:
                    break

                new_d = interval_lower + val
                diff_d = abs(new_d - d)
                m1 = int(math.ceil(diff_d / 2.0))
                m2 = int(math.floor(diff_d / 2.0))

                if p1 >= p2:
                    p1_new = p1 + m1
                    p2_new = p2 - m2
                else:
                    p1_new = p1 - m1
                    p2_new = p2 + m2

                # Bound check
                if 0 <= p1_new <= 255 and 0 <= p2_new <= 255:
                    out[y, x, c] = p1_new
                    out[y, x + 1, c] = p2_new

            if bit_idx >= total_bits:
                break
        if bit_idx >= total_bits:
            break

    return np.clip(out, 0, 255).astype(np.uint8)


# ==============================================================================
# 3. FFT Steganography (Mid-frequency Annular Embedding)
# ==============================================================================
def embed_fft_stego(img_arr: Any, payload_bits: List[int]) -> Any:
    """
    Frequency-domain steganography using 2D FFT.
    Alters magnitude in a calibrated symmetric mid-frequency annular band.
    """
    if not HAS_NUMPY:
        return img_arr

    h, w, ch = img_arr.shape
    out = img_arr.copy().astype(float)
    rng = np.random.RandomState(42)

    # Create coordinate grid for mid-frequency circle
    y_coords = np.linspace(-1, 1, h)
    x_coords = np.linspace(-1, 1, w)
    xx, yy = np.meshgrid(x_coords, y_coords)
    radius = np.sqrt(xx**2 + yy**2)
    # Mid-frequency band mask
    band_mask = (radius >= 0.25) & (radius <= 0.60)

    bit_idx = 0
    total_bits = len(payload_bits)

    for c in range(min(ch, 3)):
        f_transform = np.fft.fftshift(np.fft.fft2(out[:, :, c]))
        magnitude = np.abs(f_transform)
        phase = np.angle(f_transform)

        # Modulate magnitude gently in band
        perturbation = np.zeros_like(magnitude)
        band_indices = np.where(band_mask)
        num_band_pts = len(band_indices[0])

        for i in range(num_band_pts):
            if bit_idx >= total_bits:
                bit_idx = 0  # cycle through payload
            b = payload_bits[bit_idx]
            # Symmetrically shift magnitude
            delta = 1.8 if b == 1 else -1.8
            py, px = band_indices[0][i], band_indices[1][i]
            perturbation[py, px] = delta
            bit_idx += 1

        mod_magnitude = np.maximum(0, magnitude + perturbation)
        mod_fft = mod_magnitude * np.exp(1j * phase)
        recon = np.real(np.fft.ifft2(np.fft.ifftshift(mod_fft)))
        out[:, :, c] = recon

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ==============================================================================
# 4. LSB Embedding with Controlled Payload bpp
# ==============================================================================
def embed_lsb_stego(img_arr: Any, payload_bits: List[int]) -> Any:
    """Embeds sequential payload bits into least significant bit."""
    if not HAS_NUMPY:
        return img_arr
    h, w, ch = img_arr.shape
    out = img_arr.copy()
    bit_idx = 0
    total_bits = len(payload_bits)

    for y in range(h):
        for x in range(w):
            for c in range(min(ch, 3)):
                if bit_idx < total_bits:
                    out[y, x, c] = (out[y, x, c] & ~1) | payload_bits[bit_idx]
                    bit_idx += 1
                else:
                    return out
    return out


# ==============================================================================
# 5. Reproducible Benchmark Generator
# ==============================================================================
def create_controlled_benchmark_dataset(
    dataset_dir: str = "dataset",
    num_sources: int = 40,
    crop_size: int = 128
) -> Any:
    """
    Generates a rigorous research dataset with:
    - COVER
    - LSB (at 0.05, 0.10, 0.20, 0.40 bpp)
    - PVD (Wu & Tsai)
    - DCT (8x8 Block Frequency)
    - FFT (2D Annular Frequency)
    - UNKNOWN / generalization samples

    Ensures zero data leakage: 70% Train, 15% Val, 15% Test strictly split by unique source_id.
    """
    if not (HAS_NUMPY and HAS_PIL and HAS_PANDAS):
        raise RuntimeError("NumPy, Pillow, and Pandas are required to generate the benchmark dataset.")

    for sub in ["cover", "lsb", "pvd", "dct", "fft", "unknown"]:
        os.makedirs(os.path.join(dataset_dir, sub), exist_ok=True)

    rows = []
    rng = np.random.RandomState(42)

    total_pixels = crop_size * crop_size * 3

    for i in range(1, num_sources + 1):
        source_id = f"SRC_{i:03d}"
        w, h = crop_size, crop_size

        # Create natural photorealistic texture/gradient carrier
        x_coords = np.linspace(0, 1, w)
        y_coords = np.linspace(0, 1, h)
        xx, yy = np.meshgrid(x_coords, y_coords)

        # Diverse structural textures: landscape, gradient, high-frequency edges
        if i % 3 == 0:
            # High-texture edge pattern
            base = (np.sin(xx * 12.0) * np.cos(yy * 12.0) + 1.0) * 80.0
            noise = rng.normal(0, 12, (h, w))
        elif i % 3 == 1:
            # Smooth photographic gradient
            base = (xx * 140.0 + yy * 80.0)
            noise = rng.normal(0, 4, (h, w))
        else:
            # Radial camera-sensor style pattern
            rad = np.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
            base = (np.cos(rad * 10.0) + 1.0) * 100.0
            noise = rng.normal(0, 8, (h, w))

        chan_r = np.clip(base + noise + 25, 0, 255).astype(np.uint8)
        chan_g = np.clip(base * 0.9 + noise + 40, 0, 255).astype(np.uint8)
        chan_b = np.clip(base * 1.1 + noise + 15, 0, 255).astype(np.uint8)
        cover_arr = np.stack([chan_r, chan_g, chan_b], axis=2)

        # 1. Clean Cover Image
        cover_path = os.path.join(dataset_dir, "cover", f"cover_{i:03d}.png")
        Image.fromarray(cover_arr).save(cover_path)
        rows.append({
            "image_path": cover_path,
            "source_id": source_id,
            "label": 0,
            "technique": "COVER",
            "payload_size": 0,
            "payload_bpp": 0.0,
            "width": w,
            "height": h,
            "format": "PNG"
        })

        # 2. LSB Variants (Controlled BPP: 0.05, 0.10, 0.20, 0.40)
        bpp_rates = [0.05, 0.10, 0.20, 0.40]
        chosen_bpp = bpp_rates[(i - 1) % len(bpp_rates)]
        num_payload_bits = int(round(w * h * chosen_bpp))
        secret_payload_bits = rng.randint(0, 2, num_payload_bits).tolist()

        lsb_arr = embed_lsb_stego(cover_arr, secret_payload_bits)
        lsb_path = os.path.join(dataset_dir, "lsb", f"lsb_{i:03d}.png")
        Image.fromarray(lsb_arr).save(lsb_path)
        rows.append({
            "image_path": lsb_path,
            "source_id": source_id,
            "label": 1,
            "technique": "LSB",
            "payload_size": num_payload_bits // 8,
            "payload_bpp": chosen_bpp,
            "width": w,
            "height": h,
            "format": "PNG"
        })

        # 3. PVD Stego (Wu & Tsai)
        pvd_bits = rng.randint(0, 2, int(w * h * 0.15)).tolist()
        pvd_arr = embed_pvd_stego(cover_arr, pvd_bits)
        pvd_path = os.path.join(dataset_dir, "pvd", f"pvd_{i:03d}.png")
        Image.fromarray(pvd_arr).save(pvd_path)
        rows.append({
            "image_path": pvd_path,
            "source_id": source_id,
            "label": 1,
            "technique": "PVD",
            "payload_size": len(pvd_bits) // 8,
            "payload_bpp": 0.15,
            "width": w,
            "height": h,
            "format": "PNG"
        })

        # 4. DCT Frequency Stego (8x8 Block AC embedding)
        dct_bits = rng.randint(0, 2, int(w * h * 0.08)).tolist()
        dct_arr = embed_dct_stego(cover_arr, dct_bits)
        dct_path = os.path.join(dataset_dir, "dct", f"dct_{i:03d}.png")
        Image.fromarray(dct_arr).save(dct_path)
        rows.append({
            "image_path": dct_path,
            "source_id": source_id,
            "label": 1,
            "technique": "DCT",
            "payload_size": len(dct_bits) // 8,
            "payload_bpp": 0.08,
            "width": w,
            "height": h,
            "format": "PNG"
        })

        # 5. FFT Frequency Stego (Annular ring embedding)
        fft_bits = rng.randint(0, 2, int(w * h * 0.05)).tolist()
        fft_arr = embed_fft_stego(cover_arr, fft_bits)
        fft_path = os.path.join(dataset_dir, "fft", f"fft_{i:03d}.png")
        Image.fromarray(fft_arr).save(fft_path)
        rows.append({
            "image_path": fft_path,
            "source_id": source_id,
            "label": 1,
            "technique": "FFT",
            "payload_size": len(fft_bits) // 8,
            "payload_bpp": 0.05,
            "width": w,
            "height": h,
            "format": "PNG"
        })

        # 6. Unseen / UNKNOWN Technique for generalization evaluation (Leave-one-out testing)
        if i % 4 == 0:
            unknown_arr = cover_arr.copy()
            # Multi-channel inverted bitplane perturbation
            unknown_arr[:, :, 1] ^= (rng.randint(0, 2, (h, w), dtype=np.uint8) & (cover_arr[:, :, 0] > 120).astype(np.uint8))
            unk_path = os.path.join(dataset_dir, "unknown", f"unknown_{i:03d}.png")
            Image.fromarray(unknown_arr).save(unk_path)
            rows.append({
                "image_path": unk_path,
                "source_id": source_id,
                "label": 1,
                "technique": "UNKNOWN",
                "payload_size": 64,
                "payload_bpp": 0.04,
                "width": w,
                "height": h,
                "format": "PNG"
            })

    df = pd.DataFrame(rows)
    # Source-level split: 70% Train, 15% Val, 15% Test
    df = split_dataset_by_source(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    manifest_path = "dataset_manifest.csv"
    df.to_csv(manifest_path, index=False)
    # Duplicate into dataset/dataset.csv for backward compatibility
    df.to_csv(os.path.join(dataset_dir, "dataset.csv"), index=False)

    print(f"[Dataset Generator] Successfully built {len(df)} images across {num_sources} source groups.")
    print(f"                     Train: {len(df[df['split']=='train'])}, Val: {len(df[df['split']=='val'])}, Test: {len(df[df['split']=='test'])}")
    print(f"                     Manifest saved to {manifest_path}")
    return df


# ==============================================================================
# 6. Source-Level Split Function (Zero Data Leakage)
# ==============================================================================
def split_dataset_by_source(
    df: Any,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Any:
    """
    Splits the dataset strictly by source_id to prevent data leakage.
    All variations (cover, lsb, pvd, dct, fft) stemming from the same original image
    remain grouped in the same partition.
    """
    unique_sources = sorted(list(df["source_id"].unique()))
    rng = random.Random(seed)
    rng.shuffle(unique_sources)

    n_total = len(unique_sources)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))

    train_sources = set(unique_sources[:n_train])
    val_sources = set(unique_sources[n_train:n_train + n_val])
    test_sources = set(unique_sources[n_train + n_val:])

    # Guarantee test partition has at least one source
    if not test_sources and len(unique_sources) >= 3:
        pop_source = unique_sources[-1]
        val_sources.discard(pop_source)
        test_sources.add(pop_source)

    def assign_split(src_id):
        if src_id in train_sources:
            return "train"
        elif src_id in val_sources:
            return "val"
        else:
            return "test"

    df_split = df.copy()
    df_split["split"] = df_split["source_id"].apply(assign_split)
    return df_split


# ==============================================================================
# 7. PyTorch Dataset with Native-Resolution Patch Cropping
# ==============================================================================
if HAS_TORCH:
    class StegoDataset(Dataset):
        """
        Steganalysis PyTorch Dataset.
        CRITICAL: Never applies spatial bilinear/bicubic resizing, which destroys LSB noise.
        Instead, extracts an un-interpolated 128x128 crop at native resolution.
        """
        def __init__(self, df: Any, crop_size: int = 128, is_train: bool = True):
            self.df = df.reset_index(drop=True)
            self.crop_size = crop_size
            self.is_train = is_train

            if is_train:
                self.crop_op = transforms.RandomCrop((crop_size, crop_size))
            else:
                self.crop_op = transforms.CenterCrop((crop_size, crop_size))

            self.to_tensor = transforms.ToTensor()

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int) -> Tuple[Any, int, int]:
            row = self.df.iloc[idx]
            image_path = row["image_path"]

            if os.path.exists(image_path) and HAS_PIL:
                img = Image.open(image_path).convert("RGB")
            else:
                img = Image.new("RGB", (self.crop_size, self.crop_size), color=(128, 128, 128))

            w, h = img.size
            if w < self.crop_size or h < self.crop_size:
                pad_w = max(0, self.crop_size - w)
                pad_h = max(0, self.crop_size - h)
                img = transforms.functional.pad(img, (0, 0, pad_w, pad_h), fill=0)

            cropped = self.crop_op(img)
            tensor = self.to_tensor(cropped)  # Scale to [0, 1] without ImageNet mean shift

            raw_lbl = str(row["label"]).strip().upper()
            binary_label = 1 if raw_lbl in ("STEGO", "1") else 0
            technique_str = str(row.get("technique", "UNKNOWN")).strip().upper()
            technique_idx = TECHNIQUE_MAP.get(technique_str, 5)

            return tensor, binary_label, technique_idx
else:
    class StegoDataset:
        def __init__(self, *args, **kwargs):
            pass


if __name__ == "__main__":
    create_controlled_benchmark_dataset()
