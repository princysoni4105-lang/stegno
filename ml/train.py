#!/usr/bin/env python3
"""Reproducible Training Pipeline for Steganalysis CNN.

Enforces:
1. Pre-training hard validation check (Zero Data Leakage, No Cross-Split Source Contamination).
2. Native resolution 128x128 cropping without interpolation to protect LSB residuals.
3. SRM Residual Filter Bank + TLU clamping + dual-head classification (Cover vs Stego & Technique).
4. Validation-based checkpointing (Best model selected strictly on validation F1/loss, NEVER on test set).
5. Validation-based decision threshold calibration across candidate values [0.30 .. 0.70].
6. Complete tracking: training_history.csv, checkpoints, best_model_metadata.json.
7. Single-pass independent test evaluation using frozen calibrated threshold.
"""
import os
import sys

# CRITICAL: Place repository root at the top of sys.path BEFORE any local imports
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import json
import random
import argparse
import datetime
from typing import Dict, Any, Optional, List, Tuple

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
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from ml.model import StegoNet, TECHNIQUE_NAMES
from ml.dataset import StegoDataset
from ml.validate_dataset import validate_dataset


def set_seed(seed: int = 2026):
    random.seed(seed)
    if HAS_NUMPY:
        np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def calibrate_decision_threshold(
    model: Any,
    val_loader: Any,
    device: Any,
    candidate_thresholds: List[float] = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
) -> Tuple[float, Dict[str, Any]]:
    """
    Evaluates candidate thresholds strictly on the validation set.
    Selects the optimal threshold that maximizes validation F1 while penalizing false positives.
    Freezes the selected threshold for subsequent test evaluation.
    """
    model.eval()
    val_y_true = []
    val_y_probs = []

    with torch.no_grad():
        for images, labels_bin, _ in val_loader:
            images = images.to(device)
            logits_bin, _ = model(images)
            probs = torch.softmax(logits_bin, dim=1)[:, 1].cpu().numpy()

            val_y_true.extend(labels_bin.numpy().tolist())
            val_y_probs.extend(probs.tolist())

    y_true = np.array(val_y_true)
    y_probs = np.array(val_y_probs)

    best_th = 0.50
    best_f1 = -1.0
    th_results = {}

    for th in candidate_thresholds:
        preds = (y_probs >= th).astype(int)
        tp = int(np.sum((y_true == 1) & (preds == 1)))
        tn = int(np.sum((y_true == 0) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        fn = int(np.sum((y_true == 1) & (preds == 0)))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = float((tp + tn) / max(1, len(y_true)))

        th_results[f"{th:.2f}"] = {
            "threshold": th,
            "f1_score": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "accuracy": round(acc, 4),
            "false_positives": fp,
            "false_negatives": fn
        }

        if f1 > best_f1:
            best_f1 = f1
            best_th = th

    calibration_artifact = {
        "calibrated_threshold": best_th,
        "best_validation_f1": round(best_f1, 4),
        "calibration_dataset": "VALIDATION_SET_ONLY",
        "tested_thresholds": th_results,
        "calibrated_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()
    }

    os.makedirs("results", exist_ok=True)
    with open("results/calibrated_threshold.json", "w") as f:
        json.dump(calibration_artifact, f, indent=2)

    print(f"[Threshold Calibration] Selected optimal threshold: {best_th:.2f} (Val F1: {best_f1:.4f})")
    return best_th, calibration_artifact


def train_model(
    manifest_path: str = "dataset/manifests/dataset_manifest.csv",
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.0001,
    weight_decay: float = 0.0001,
    patience: int = 8,
    crop_size: int = 128,
    seed: int = 2026,
    resume: bool = False,
    bpp_experiment: str = "all",
    progress_callback: Optional[Any] = None
) -> Dict[str, Any]:
    print("=" * 70)
    print("HYBRID STEGANALYSIS CNN — REPRODUCIBLE RESEARCH TRAINING")
    print("=" * 70)
    print(f"Random Seed           : {seed}")
    print(f"Epochs                : {epochs}")
    print(f"Batch Size            : {batch_size}")
    print(f"Learning Rate         : {lr}")
    print(f"Early Stop Patience   : {patience}")
    print(f"Native Crop Size      : {crop_size}x{crop_size} (Un-interpolated)")
    print(f"BPP Experiment Filter : {bpp_experiment}")
    print("=" * 70)

    set_seed(seed)

    os.makedirs("ml/checkpoints", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/errors", exist_ok=True)

    if not os.path.exists(manifest_path):
        if os.path.exists("dataset_manifest.csv"):
            manifest_path = "dataset_manifest.csv"
        elif os.path.exists("dataset/dataset.csv"):
            manifest_path = "dataset/dataset.csv"
        else:
            raise FileNotFoundError(f"Manifest '{manifest_path}' not found. Please run 'python ml/generate_dataset.py' first.")

    # 1. HARD VALIDATION AUDIT (Halts if leakage is present)
    audit_res = validate_dataset(manifest_path)
    if audit_res.get("status") != "PASSED":
        raise RuntimeError("Pre-training audit failed. Fix dataset leakage before continuing.")

    if not HAS_TORCH:
        err_msg = "PyTorch is required to train the CNN. Install via pip3 install torch torchvision."
        print(f"[ML Train Error] {err_msg}")
        return {"status": "error", "message": err_msg}

    df = pd.read_csv(manifest_path)

    # Optional BPP filter for Experiments B-E (e.g. 0.05, 0.10, 0.20, 0.40)
    if bpp_experiment != "all":
        try:
            target_bpp = float(bpp_experiment)
            print(f"[Experiment Mode] Filtering dataset for BPP={target_bpp:.2f} vs Clean Cover...")
            df = df[(df["label"] == "COVER") | ((df["technique"] == "LSB") & np.isclose(df["payload_bpp"], target_bpp, atol=0.015))].reset_index(drop=True)
        except ValueError:
            pass

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    print(f"\nPartitions: Train={len(df_train):,} | Val={len(df_val):,} | Held-out Test={len(df_test):,}")
    print(f"Unique source groups: {df['source_id'].nunique():,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Active Computation Device: {device}")

    # 2. PyTorch DataLoaders with Native-Resolution Cropping
    train_ds = StegoDataset(df_train, crop_size=crop_size, is_train=True)
    val_ds = StegoDataset(df_val, crop_size=crop_size, is_train=False)

    # Ensure effective batch size does not exceed partition size
    actual_batch_size = min(batch_size, max(2, len(train_ds) // 2)) if len(train_ds) > 0 else batch_size
    train_loader = DataLoader(train_ds, batch_size=actual_batch_size, shuffle=True, drop_last=(len(train_ds) > actual_batch_size))
    val_loader = DataLoader(val_ds, batch_size=actual_batch_size, shuffle=False)

    # 3. Model & Loss Criteria
    model = StegoNet(num_techniques=len(TECHNIQUE_NAMES)).to(device)

    # Balance weights if class distribution is imbalanced
    num_cover = (df_train["label"] == "COVER").sum() + (df_train["label"] == 0).sum()
    num_stego = (df_train["label"] == "STEGO").sum() + (df_train["label"] == 1).sum()
    w_cover = float(num_stego) / max(1.0, float(num_cover + num_stego))
    w_stego = float(num_cover) / max(1.0, float(num_cover + num_stego))
    class_weights = torch.tensor([w_cover, w_stego], dtype=torch.float32).to(device)

    criterion_bin = nn.CrossEntropyLoss(weight=class_weights)
    criterion_tech = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    patience_counter = 0

    best_checkpoint_path = "ml/checkpoints/best_model.pth"
    last_checkpoint_path = "ml/checkpoints/last_model.pth"

    # Resume support
    if resume and os.path.exists(last_checkpoint_path):
        print(f"[Resume] Loading state from previous checkpoint '{last_checkpoint_path}'...")
        try:
            model.load_state_dict(torch.load(last_checkpoint_path, map_location=device))
        except Exception as e:
            print(f"[Resume Warning] Could not resume: {e}")

    history_rows = []

    # 4. Training Loop
    print("\nStarting Training Loop...")
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_tp = 0
        train_fp = 0
        train_fn = 0

        for images, labels_bin, labels_tech in train_loader:
            images = images.to(device)
            labels_bin = labels_bin.to(device)
            labels_tech = labels_tech.to(device)

            optimizer.zero_grad()
            logits_bin, logits_tech = model(images)

            loss_bin = criterion_bin(logits_bin, labels_bin)
            loss_tech = criterion_tech(logits_tech, labels_tech)
            total_loss = loss_bin + 0.40 * loss_tech

            total_loss.backward()
            optimizer.step()

            bs = images.size(0)
            train_loss += total_loss.item() * bs
            preds_bin = torch.argmax(logits_bin, dim=1)
            train_correct += (preds_bin == labels_bin).sum().item()
            train_total += bs

            train_tp += ((preds_bin == 1) & (labels_bin == 1)).sum().item()
            train_fp += ((preds_bin == 1) & (labels_bin == 0)).sum().item()
            train_fn += ((preds_bin == 0) & (labels_bin == 1)).sum().item()

        epoch_train_loss = train_loss / max(1, train_total)
        epoch_train_acc = train_correct / max(1, train_total)
        train_prec = float(train_tp / (train_tp + train_fp)) if (train_tp + train_fp) > 0 else 0.0
        train_rec = float(train_tp / (train_tp + train_fn)) if (train_tp + train_fn) > 0 else 0.0
        train_f1 = float((2 * train_prec * train_rec) / (train_prec + train_rec)) if (train_prec + train_rec) > 0 else 0.0

        # Validation Pass
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_tp = 0
        val_fp = 0
        val_fn = 0

        with torch.no_grad():
            for images, labels_bin, labels_tech in val_loader:
                images = images.to(device)
                labels_bin = labels_bin.to(device)
                labels_tech = labels_tech.to(device)

                logits_bin, logits_tech = model(images)
                loss_b = criterion_bin(logits_bin, labels_bin)
                loss_t = criterion_tech(logits_tech, labels_tech)

                bs = images.size(0)
                val_loss += (loss_b + 0.40 * loss_t).item() * bs
                preds_b = torch.argmax(logits_bin, dim=1)
                val_correct += (preds_b == labels_bin).sum().item()
                val_total += bs

                val_tp += ((preds_b == 1) & (labels_bin == 1)).sum().item()
                val_fp += ((preds_b == 1) & (labels_bin == 0)).sum().item()
                val_fn += ((preds_b == 0) & (labels_bin == 1)).sum().item()

        epoch_val_loss = val_loss / max(1, val_total)
        epoch_val_acc = val_correct / max(1, val_total)
        val_prec = float(val_tp / (val_tp + val_fp)) if (val_tp + val_fp) > 0 else 0.0
        val_rec = float(val_tp / (val_tp + val_fn)) if (val_tp + val_fn) > 0 else 0.0
        epoch_val_f1 = float((2 * val_prec * val_rec) / (val_prec + val_rec)) if (val_prec + val_rec) > 0 else 0.0

        scheduler.step(epoch_val_loss)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc*100:.1f}% F1: {train_f1:.3f} | "
            f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc*100:.1f}% F1: {epoch_val_f1:.3f}"
        )

        history_rows.append({
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 4),
            "validation_loss": round(epoch_val_loss, 4),
            "train_accuracy": round(epoch_train_acc, 4),
            "validation_accuracy": round(epoch_val_acc, 4),
            "train_precision": round(train_prec, 4),
            "validation_precision": round(val_prec, 4),
            "train_recall": round(train_rec, 4),
            "validation_recall": round(val_rec, 4),
            "train_f1": round(train_f1, 4),
            "validation_f1": round(epoch_val_f1, 4)
        })

        if progress_callback:
            progress_callback(history_rows[-1])

        # Save last checkpoint
        torch.save(model.state_dict(), last_checkpoint_path)

        # Checkpoint selection strictly on validation F1 / validation loss (NEVER test set!)
        if epoch_val_f1 > best_val_f1 or (epoch_val_f1 == best_val_f1 and epoch_val_loss < best_val_loss):
            best_val_f1 = epoch_val_f1
            best_val_loss = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_checkpoint_path)
            print(f"  ★ New best validation model saved! (Val F1: {epoch_val_f1:.4f}, Loss: {epoch_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[Early Stopping] Triggered after {patience} epochs without validation improvement.")
                break

    # Save training history CSV
    df_hist = pd.DataFrame(history_rows)
    df_hist.to_csv("results/training_history.csv", index=False)
    df_hist[["epoch", "train_loss"]].rename(columns={"train_loss": "loss"}).to_csv("results/metrics/training_loss.csv", index=False)
    df_hist[["epoch", "validation_loss"]].rename(columns={"validation_loss": "loss"}).to_csv("results/metrics/validation_loss.csv", index=False)

    # 5. Validation-Based Decision Threshold Calibration
    print("\nCalibrating Decision Boundary on Validation Partition...")
    # Load best checkpoint for calibration
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
    calibrated_th, cal_artifact = calibrate_decision_threshold(model, val_loader, device)

    # Save Training Config Record
    config_record = {
        "epochs": epochs,
        "batch_size": actual_batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "crop_size": crop_size,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_f1": round(best_val_f1, 4),
        "calibrated_threshold": calibrated_th,
        "bpp_experiment": bpp_experiment
    }
    with open("ml/checkpoints/training_config.json", "w") as f:
        json.dump(config_record, f, indent=2)

    # 6. Final Evaluation on Held-Out Test Set (Single Pass, Zero Leakage)
    print("\nExecuting Independent Single-Pass Evaluation on Held-Out Test Set...")
    from ml.evaluate import evaluate_model
    test_metrics = evaluate_model(
        manifest_path=manifest_path,
        checkpoint_path=best_checkpoint_path,
        threshold_config_path="results/calibrated_threshold.json",
        crop_size=crop_size,
        batch_size=actual_batch_size
    )

    # 7. Model Metadata Record
    meta = {
        "model_architecture": "StegoNet (SRM High-Pass Residual Filter Bank + TLU Clamping + Dual-Head)",
        "training_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_seed": seed,
        "dataset_size": len(df),
        "source_groups": int(df["source_id"].nunique()),
        "partitions": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_test)
        },
        "epochs_trained": len(history_rows),
        "best_validation_f1": round(best_val_f1, 4),
        "best_validation_loss": round(best_val_loss, 4),
        "calibrated_threshold": calibrated_th,
        "held_out_test_metrics": test_metrics.get("overall_metrics", {}),
        "payload_wise_breakdown": test_metrics.get("payload_breakdown", [])
    }
    with open("ml/checkpoints/best_model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("TRAINING & EVALUATION COMPLETE")
    print(f"Best Checkpoint Saved : {best_checkpoint_path}")
    print(f"Training History      : results/training_history.csv")
    print(f"Calibrated Threshold  : {calibrated_th:.2f}")
    print(f"Test Accuracy         : {test_metrics.get('overall_metrics', {}).get('accuracy', 0)*100:.2f}%")
    print(f"Test F1-Score         : {test_metrics.get('overall_metrics', {}).get('f1_score', 0):.4f}")
    print(f"Test ROC-AUC          : {test_metrics.get('overall_metrics', {}).get('roc_auc', 0):.4f}")
    print("=" * 70)

    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproducible Training Pipeline for Steganalysis CNN")
    parser.add_argument("--dataset", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--manifest", type=str, default="dataset/manifests/dataset_manifest.csv", help="Manifest path")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    parser.add_argument("--crop-size", type=int, default=128, help="Un-interpolated crop size")
    parser.add_argument("--seed", type=int, default=2026, help="Reproducible random seed")
    parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
    parser.add_argument("--quick-test", action="store_true", help="Quick run (5 epochs, batch 16)")
    parser.add_argument("--bpp-experiment", type=str, default="all", help="all | 0.05 | 0.10 | 0.20 | 0.40")
    args = parser.parse_args()

    if args.quick_test:
        epochs = 5
        batch_size = 16
        patience = 3
    else:
        epochs = args.epochs
        batch_size = args.batch_size
        patience = args.patience

    train_model(
        manifest_path=args.manifest,
        epochs=epochs,
        batch_size=batch_size,
        lr=args.lr,
        patience=patience,
        crop_size=args.crop_size,
        seed=args.seed,
        resume=args.resume,
        bpp_experiment=args.bpp_experiment
    )
