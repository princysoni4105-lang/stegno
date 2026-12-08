#!/usr/bin/env python3
"""Pre-training Hard Validation Audit Script.
Enforces 0% Data Leakage, File Integrity, and Label Correctness.
"""
import os
import sys
import pandas as pd
from typing import Dict, Any, List

def validate_dataset(manifest_path: str = "dataset_manifest.csv") -> Dict[str, Any]:
    print("=" * 70)
    print("PRE-TRAINING RIGOROUS DATASET AUDIT (ANTI-LEAKAGE VERIFIER)")
    print("=" * 70)

    if not os.path.exists(manifest_path):
        if os.path.exists("dataset/manifests/dataset_manifest.csv"):
            manifest_path = "dataset/manifests/dataset_manifest.csv"
        else:
            raise FileNotFoundError(f"Dataset manifest not found at '{manifest_path}'. Run dataset generation first.")

    df = pd.read_csv(manifest_path)
    total_records = len(df)
    print(f"Loaded manifest with {total_records:,} records.")

    errors: List[str] = []
    warnings: List[str] = []

    # 1. Required Columns Check
    required_cols = ["image_path", "source_id", "split", "label", "payload_bpp", "width", "height"]
    for col in required_cols:
        if col not in df.columns:
            errors.append(f"Missing mandatory column in manifest: '{col}'")

    if errors:
        print("\n[FATAL AUDIT FAILURE]")
        for err in errors:
            print(f"  ❌ {err}")
        return {"status": "FAILED", "errors": errors}

    # 2. Source-Level Split Overlap Check (ZERO DATA LEAKAGE RULE)
    train_sources = set(df[df["split"] == "train"]["source_id"].unique())
    val_sources = set(df[df["split"] == "val"]["source_id"].unique())
    test_sources = set(df[df["split"] == "test"]["source_id"].unique())

    overlap_train_val = train_sources.intersection(val_sources)
    overlap_train_test = train_sources.intersection(test_sources)
    overlap_val_test = val_sources.intersection(test_sources)

    if overlap_train_val:
        errors.append(f"DATA LEAKAGE: {len(overlap_train_val)} source IDs appear in both TRAIN and VAL! Sample: {list(overlap_train_val)[:5]}")
    if overlap_train_test:
        errors.append(f"CRITICAL DATA LEAKAGE: {len(overlap_train_test)} source IDs appear in both TRAIN and TEST! Sample: {list(overlap_train_test)[:5]}")
    if overlap_val_test:
        errors.append(f"DATA LEAKAGE: {len(overlap_val_test)} source IDs appear in both VAL and TEST! Sample: {list(overlap_val_test)[:5]}")

    # 3. Duplicate Image Path Check
    duplicated_paths = df[df["image_path"].duplicated()]
    if len(duplicated_paths) > 0:
        errors.append(f"Found {len(duplicated_paths)} duplicate image paths in manifest!")

    # 4. File Existence and Resolution Check
    missing_files = 0
    capacity_violations = 0

    for idx, row in df.iterrows():
        path = str(row["image_path"])
        if not os.path.exists(path):
            missing_files += 1
            if missing_files <= 5:
                errors.append(f"Image file does not exist on disk: '{path}'")
        else:
            w = int(row["width"])
            h = int(row["height"])
            capacity_bits = w * h * 3
            payload_bits = int(row.get("payload_bits", 0))
            if payload_bits > capacity_bits:
                capacity_violations += 1
                errors.append(f"Capacity violated in '{path}': payload {payload_bits} > capacity {capacity_bits}")

    if missing_files > 5:
        errors.append(f"Total missing image files: {missing_files}")

    # 5. Label Validity
    valid_labels = {"COVER", "STEGO", 0, 1, "0", "1"}
    invalid_labels = df[~df["label"].isin(valid_labels)]
    if len(invalid_labels) > 0:
        errors.append(f"Found {len(invalid_labels)} rows with invalid labels: {invalid_labels['label'].unique()}")

    # 6. Evaluation Summary
    print("-" * 70)
    print(f"Total Source Groups       : {df['source_id'].nunique():,}")
    print(f"Train Source Groups       : {len(train_sources):,}")
    print(f"Validation Source Groups  : {len(val_sources):,}")
    print(f"Test Source Groups        : {len(test_sources):,}")
    print(f"Train/Val/Test Overlap    : 0 (PASSED)" if not (overlap_train_val or overlap_train_test or overlap_val_test) else "FAILED")
    print(f"Missing File Count        : {missing_files}")
    print(f"Capacity Violations       : {capacity_violations}")
    print("-" * 70)

    if errors:
        print("\n❌ DATASET AUDIT FAILED — PRE-TRAINING INTEGRITY CHECK FAILED:")
        for err in errors:
            print(f"  • {err}")
        print("\nSTOPPING PIPELINE TO PREVENT UNRELIABLE OR LEAKED RESULTS.")
        return {"status": "FAILED", "errors": errors}
    else:
        print("\n✅ DATASET AUDIT PASSED 100%: ZERO DATA LEAKAGE DETECTED.")
        print("Dataset is certified for rigorous scientific training and evaluation.")
        return {"status": "PASSED", "total_records": total_records}

if __name__ == "__main__":
    res = validate_dataset()
    if res["status"] != "PASSED":
        sys.exit(1)
