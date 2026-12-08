"""CNN training pipeline with early stopping, LR scheduling, and artifact generation."""
import os
import json
import random
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from ml.model import StegoNet
from ml.dataset import StegoDataset, split_dataset_by_source, TECHNIQUE_NAMES
from analysis.visualization import generate_training_curve_plot


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_synthetic_benchmark(dataset_dir: str = "dataset", num_sources: int = 30) -> pd.DataFrame:
    """
    Creates a controlled benchmark dataset with Cover, LSB, PVD, DCT, and FFT samples.
    """
    from PIL import Image
    os.makedirs(os.path.join(dataset_dir, "cover"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "lsb"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "pvd"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "dct"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "fft"), exist_ok=True)

    rows = []
    rng = np.random.RandomState(42)

    for i in range(1, num_sources + 1):
        source_id = f"SRC_{i:03d}"
        w, h = 128, 128

        # Generate realistic gradient/texture cover image
        x_coords = np.linspace(0, 1, w)
        y_coords = np.linspace(0, 1, h)
        xx, yy = np.meshgrid(x_coords, y_coords)
        base_pattern = (np.sin(xx * 5) * np.cos(yy * 5) + 1.0) * 100
        noise = rng.normal(0, 10, (h, w))
        channel_r = np.clip(base_pattern + noise + 20, 0, 255).astype(np.uint8)
        channel_g = np.clip(base_pattern * 0.8 + noise + 40, 0, 255).astype(np.uint8)
        channel_b = np.clip(base_pattern * 1.2 + noise + 10, 0, 255).astype(np.uint8)
        cover_arr = np.stack([channel_r, channel_g, channel_b], axis=2)

        cover_path = os.path.join(dataset_dir, "cover", f"cover_{i:03d}.png")
        Image.fromarray(cover_arr).save(cover_path)
        rows.append({
            "image_path": cover_path,
            "source_id": source_id,
            "label": 0,
            "technique": "COVER",
            "width": w,
            "height": h,
            "format": "PNG",
            "payload_size": 0
        })

        # 1. LSB Stego: Replace LSB with random pseudo-message
        lsb_arr = cover_arr.copy()
        secret_bits = rng.randint(0, 2, (h, w, 3), dtype=np.uint8)
        lsb_arr = (lsb_arr & ~1) | secret_bits
        lsb_path = os.path.join(dataset_dir, "lsb", f"lsb_{i:03d}.png")
        Image.fromarray(lsb_arr).save(lsb_path)
        rows.append({
            "image_path": lsb_path,
            "source_id": source_id,
            "label": 1,
            "technique": "LSB",
            "width": w,
            "height": h,
            "format": "PNG",
            "payload_size": (w * h * 3) // 8
        })

        # 2. PVD Stego: Modify adjacent pixel differences in edge regions
        pvd_arr = cover_arr.copy()
        diff = rng.choice([-3, -2, 2, 3], size=(h, w, 3))
        pvd_arr = np.clip(pvd_arr.astype(int) + diff, 0, 255).astype(np.uint8)
        pvd_path = os.path.join(dataset_dir, "pvd", f"pvd_{i:03d}.png")
        Image.fromarray(pvd_arr).save(pvd_path)
        rows.append({
            "image_path": pvd_path,
            "source_id": source_id,
            "label": 1,
            "technique": "PVD",
            "width": w,
            "height": h,
            "format": "PNG",
            "payload_size": (w * h * 3) // 16
        })

        # 3. DCT Stego: High-frequency coefficient residual perturbation
        dct_arr = cover_arr.copy().astype(float)
        freq_noise = np.sin(xx * 20) * rng.choice([-1.5, 1.5], size=(h, w))
        for c in range(3):
            dct_arr[:, :, c] = np.clip(dct_arr[:, :, c] + freq_noise, 0, 255)
        dct_path = os.path.join(dataset_dir, "dct", f"dct_{i:03d}.png")
        Image.fromarray(dct_arr.astype(np.uint8)).save(dct_path)
        rows.append({
            "image_path": dct_path,
            "source_id": source_id,
            "label": 1,
            "technique": "DCT",
            "width": w,
            "height": h,
            "format": "PNG",
            "payload_size": 256
        })

        # 4. FFT Stego: Circular frequency band alteration
        fft_arr = cover_arr.copy().astype(float)
        rad = np.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
        fft_ring = np.sin(rad * 40) * 1.8
        for c in range(3):
            fft_arr[:, :, c] = np.clip(fft_arr[:, :, c] + fft_ring, 0, 255)
        fft_path = os.path.join(dataset_dir, "fft", f"fft_{i:03d}.png")
        Image.fromarray(fft_arr.astype(np.uint8)).save(fft_path)
        rows.append({
            "image_path": fft_path,
            "source_id": source_id,
            "label": 1,
            "technique": "FFT",
            "width": w,
            "height": h,
            "format": "PNG",
            "payload_size": 128
        })

    df = pd.DataFrame(rows)
    df = split_dataset_by_source(df)
    csv_path = os.path.join(dataset_dir, "dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated benchmark dataset at {csv_path} with {len(df)} images across {num_sources} source groups.")
    return df


def train_model():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ML Train] Execution device: {device}")

    dataset_csv = "dataset/dataset.csv"
    if not os.path.exists(dataset_csv):
        df = create_synthetic_benchmark()
    else:
        df = pd.read_csv(dataset_csv)

    df_train = df[df["split"] == "train"]
    df_val = df[df["split"] == "val"]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = StegoDataset(df_train, transform=train_transform)
    val_ds = StegoDataset(df_val, transform=val_transform)

    batch_size = 8
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = StegoNet(num_techniques=len(TECHNIQUE_NAMES)).to(device)
    criterion_bin = nn.CrossEntropyLoss()
    criterion_tech = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    os.makedirs("ml/checkpoints", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    epochs = 12
    best_val_loss = float("inf")
    patience_counter = 0

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_bin = 0
        total_samples = 0

        for images, labels_bin, labels_tech in train_loader:
            images = images.to(device)
            labels_bin = labels_bin.to(device)
            labels_tech = labels_tech.to(device)

            optimizer.zero_grad()
            logits_bin, logits_tech = model(images)

            loss_bin = criterion_bin(logits_bin, labels_bin)
            loss_tech = criterion_tech(logits_tech, labels_tech)
            total_loss = loss_bin + 0.5 * loss_tech

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item() * images.size(0)
            preds_bin = torch.argmax(logits_bin, dim=1)
            correct_bin += (preds_bin == labels_bin).sum().item()
            total_samples += images.size(0)

        epoch_train_loss = running_loss / max(1, total_samples)
        epoch_train_acc = correct_bin / max(1, total_samples)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct_bin = 0
        val_total = 0

        with torch.no_grad():
            for images, labels_bin, labels_tech in val_loader:
                images = images.to(device)
                labels_bin = labels_bin.to(device)
                labels_tech = labels_tech.to(device)

                logits_bin, logits_tech = model(images)
                loss_b = criterion_bin(logits_bin, labels_bin)
                loss_t = criterion_tech(logits_tech, labels_tech)

                val_loss += (loss_b + 0.5 * loss_t).item() * images.size(0)
                preds = torch.argmax(logits_bin, dim=1)
                val_correct_bin += (preds == labels_bin).sum().item()
                val_total += images.size(0)

        epoch_val_loss = val_loss / max(1, val_total)
        epoch_val_acc = val_correct_bin / max(1, val_total)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accs.append(epoch_train_acc)
        val_accs.append(epoch_val_acc)

        scheduler.step(epoch_val_loss)

        print(f"Epoch {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc*100:.1f}% | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc*100:.1f}%")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "ml/checkpoints/best_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= 5:
                print(f"[ML Train] Early stopping triggered at epoch {epoch}")
                break

    # Save metrics history
    pd.DataFrame({"epoch": list(range(1, len(train_losses) + 1)), "loss": train_losses}).to_csv("results/metrics/training_loss.csv", index=False)
    pd.DataFrame({"epoch": list(range(1, len(val_losses) + 1)), "loss": val_losses}).to_csv("results/metrics/validation_loss.csv", index=False)

    metrics_summary = {
        "final_epoch": len(train_losses),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(max(val_accs), 4),
        "train_loss_history": [round(x, 4) for x in train_losses],
        "val_loss_history": [round(x, 4) for x in val_losses],
    }
    with open("results/metrics/training_metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    # Plot curves
    generate_training_curve_plot(
        train_losses, val_losses, train_accs, val_accs,
        "results/figures/training_curve.png"
    )
    print("[ML Train] Training finished. Checkpoint saved to ml/checkpoints/best_model.pth")


if __name__ == "__main__":
    train_model()
