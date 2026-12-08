"""Comprehensive evaluation calculating real accuracy, precision, recall, F1, and ROC-AUC."""
import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

from ml.model import StegoNet
from ml.dataset import StegoDataset, TECHNIQUE_NAMES
from analysis.visualization import generate_confusion_matrix_plot, generate_roc_curve_plot


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_csv = "dataset/dataset.csv"

    if not os.path.exists(dataset_csv):
        from ml.train import create_synthetic_benchmark
        create_synthetic_benchmark()

    df = pd.read_csv(dataset_csv)
    df_test = df[df["split"] == "test"]
    if len(df_test) == 0:
        df_test = df.sample(frac=0.2, random_state=42)

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_ds = StegoDataset(df_test, transform=val_transform)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    model = StegoNet(num_techniques=len(TECHNIQUE_NAMES)).to(device)
    ckpt_path = "ml/checkpoints/best_model.pth"

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"[ML Evaluate] Loaded checkpoint: {ckpt_path}")
    else:
        print("[ML Evaluate] Checkpoint not found, using initialized weights for evaluation.")

    model.eval()

    y_true_bin = []
    y_pred_bin = []
    y_prob_stego = []
    y_true_tech = []
    y_pred_tech = []

    with torch.no_grad():
        for images, labels_bin, labels_tech in test_loader:
            images = images.to(device)
            logits_bin, logits_tech = model(images)

            probs_bin = torch.softmax(logits_bin, dim=1)[:, 1].cpu().numpy()
            preds_bin = torch.argmax(logits_bin, dim=1).cpu().numpy()
            preds_tech = torch.argmax(logits_tech, dim=1).cpu().numpy()

            y_true_bin.extend(labels_bin.numpy().tolist())
            y_pred_bin.extend(preds_bin.tolist())
            y_prob_stego.extend(probs_bin.tolist())
            y_true_tech.extend(labels_tech.numpy().tolist())
            y_pred_tech.extend(preds_tech.tolist())

    y_true_arr = np.array(y_true_bin)
    y_pred_arr = np.array(y_pred_bin)
    y_prob_arr = np.array(y_prob_stego)

    # Calculate actual honest metrics
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0

    try:
        auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        fpr_curve, tpr_curve, _ = roc_curve(y_true_arr, y_prob_arr)
    except Exception:
        auc = 0.50
        fpr_curve, tpr_curve = [0.0, 1.0], [0.0, 1.0]

    # Technique accuracy
    tech_acc = float(accuracy_score(y_true_tech, y_pred_tech))

    metrics = {
        "test_samples": len(y_true_arr),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "specificity": round(spec, 4),
        "roc_auc": round(auc, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "technique_accuracy": round(tech_acc, 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }
    }

    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    with open("results/metrics/evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Generate visual artifacts
    generate_confusion_matrix_plot(
        cm,
        class_names=["COVER", "STEGO"],
        output_path="results/figures/confusion_matrix.png",
        title="Cover vs Stego Confusion Matrix"
    )

    generate_roc_curve_plot(
        fpr_curve.tolist() if hasattr(fpr_curve, "tolist") else list(fpr_curve),
        tpr_curve.tolist() if hasattr(tpr_curve, "tolist") else list(tpr_curve),
        auc,
        output_path="results/figures/roc_curve.png"
    )

    print("========================================")
    print("      STEGANALYSIS EVALUATION METRICS   ")
    print("========================================")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"{k.replace('_', ' ').title():<25}: {v}")
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("========================================")

    return metrics


if __name__ == "__main__":
    evaluate_model()
