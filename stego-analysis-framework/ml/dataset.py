"""Dataset loading, leakage-free source splitting, and un-interpolated preprocessing."""
import os
import random
import pandas as pd
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Any, Optional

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
    "LSB": 0,
    "PVD": 1,
    "DCT": 2,
    "FFT": 3,
    "UNKNOWN": 4
}

TECHNIQUE_NAMES = ["LSB", "PVD", "DCT", "FFT", "UNKNOWN"]


if HAS_TORCH:
    class StegoDataset(Dataset):
        """
        Steganalysis PyTorch Dataset.
        CRITICAL: Never applies spatial bilinear/bicubic resizing, which destroys LSB noise.
        Instead, extracts an un-interpolated 128x128 crop at native resolution.
        """
        def __init__(self, df: pd.DataFrame, crop_size: int = 128, is_train: bool = True):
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

            if os.path.exists(image_path):
                img = Image.open(image_path).convert("RGB")
            else:
                img = Image.new("RGB", (self.crop_size, self.crop_size), color=(128, 128, 128))

            w, h = img.size
            if w < self.crop_size or h < self.crop_size:
                pad_w = max(0, self.crop_size - w)
                pad_h = max(0, self.crop_size - h)
                img = transforms.functional.pad(img, (0, 0, pad_w, pad_h), fill=0)

            cropped = self.crop_op(img)
            tensor = self.to_tensor(cropped)

            binary_label = int(row["label"])
            technique_str = str(row.get("technique", "UNKNOWN")).upper()
            technique_idx = TECHNIQUE_MAP.get(technique_str, 4)

            return tensor, binary_label, technique_idx
else:
    class StegoDataset:
        def __init__(self, *args, **kwargs):
            pass


def split_dataset_by_source(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> pd.DataFrame:
    """
    Splits the dataset strictly by source_id to prevent data leakage.
    All variations (cover, lsb, pvd, dct, fft) stemming from the same original image
    remain grouped in the same partition.
    """
    unique_sources = sorted(df["source_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(unique_sources)

    n_total = len(unique_sources)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_sources = set(unique_sources[:n_train])
    val_sources = set(unique_sources[n_train: n_train + n_val])
    test_sources = set(unique_sources[n_train + n_val:])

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
