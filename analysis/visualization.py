"""Visualization generators for steganalysis forensics and training metrics."""
import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional


def generate_bitplane_grid(image_np: np.ndarray, output_path: str):
    """Generates an 8x3 grid visualization of all 24 bitplanes across RGB."""
    fig, axes = plt.subplots(3, 8, figsize=(16, 6))
    channels = ["Red", "Green", "Blue"]

    for c_idx in range(3):
        channel_data = image_np[:, :, c_idx]
        for bit in range(8):
            plane = ((channel_data >> bit) & 1) * 255
            ax = axes[c_idx, 7 - bit]  # Display MSB (7) on left, LSB (0) on right
            ax.imshow(plane, cmap="gray")
            ax.set_title(f"{channels[c_idx]} Bit {bit}", fontsize=8)
            ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    output_path: str,
    title: str = "Steganalysis Confusion Matrix"
):
    """Renders and saves a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap="Blues", alpha=0.85)
    fig.colorbar(cax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="left")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    ax.set_title(title, pad=20, fontweight="bold")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i, j]
            color = "white" if val > (cm.max() / 2.0) else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_roc_curve_plot(
    fpr: List[float],
    tpr: List[float],
    auc_score: float,
    output_path: str,
    title: str = "ROC Curve - Steganalysis Detector"
):
    """Renders and saves an ROC Curve plot."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Random Chance (0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_training_curve_plot(
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float],
    val_accs: List[float],
    output_path: str
):
    """Plots training and validation loss and accuracy across epochs."""
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss
    ax1.plot(epochs, train_losses, "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, val_losses, "r-s", label="Val Loss", markersize=4)
    ax1.set_title("Cross-Entropy Loss Curve", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Accuracy
    ax2.plot(epochs, train_accs, "b-o", label="Train Acc", markersize=4)
    ax2.plot(epochs, val_accs, "g-^", label="Val Acc", markersize=4)
    ax2.set_title("Classification Accuracy Curve", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
