"""Utilitas: seed, pencatatan metrik, dan visualisasi.

Pemilik file: Anggota 4.
"""
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


# ----------------------------------------------------------------- reproduksi
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({name})")
    return device


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------- pencatatan
class HistoryLogger:
    """Menyimpan metrik per epoch ke CSV agar aman bila sesi Colab terputus."""

    def __init__(self, path):
        self.path = Path(path)

    def reset(self):
        if self.path.exists():
            self.path.unlink()

    def log(self, row: dict):
        is_new = not self.path.exists()
        with self.path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if is_new:
                writer.writeheader()
            writer.writerow(row)

    def read(self):
        if not self.path.exists():
            return []
        with self.path.open(newline="") as f:
            return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

    def keep_until(self, epoch):
        """Buang baris setelah `epoch` (dipakai saat melanjutkan dari checkpoint)."""
        rows = [r for r in self.read() if r["epoch"] <= epoch]
        self.reset()
        for r in rows:
            r["epoch"] = int(r["epoch"])
            self.log(r)


# ----------------------------------------------------------------- grafik metrik
def plot_history(history, title="", save_path=None):
    """Kurva loss dan akurasi latih vs validasi dari hasil fit() atau HistoryLogger.read()."""
    if not history:
        print("History kosong.")
        return
    epochs = [r["epoch"] for r in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, [r["train_loss"] for r in history], label="latih")
    ax1.plot(epochs, [r["val_loss"] for r in history], label="validasi")
    ax1.set(xlabel="epoch", ylabel="loss", title="Loss")
    ax2.plot(epochs, [r["train_acc"] for r in history], label="latih")
    ax2.plot(epochs, [r["val_acc"] for r in history], label="validasi")
    ax2.set(xlabel="epoch", ylabel="akurasi (%)", title="Akurasi")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ----------------------------------------------------------------- evaluasi kelas
def confusion_matrix(labels, preds, num_classes):
    """Baris = kelas asli, kolom = kelas tebakan."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (np.asarray(labels), np.asarray(preds)), 1)
    return cm


def per_class_accuracy(cm, classes):
    acc = 100.0 * cm.diagonal() / cm.sum(axis=1).clip(min=1)
    for name, a in sorted(zip(classes, acc), key=lambda t: t[1]):
        print(f"{name:>8s}: {a:5.1f}%")
    return dict(zip(classes, acc.tolist()))


def plot_confusion_matrix(cm, classes, title="Confusion matrix", save_path=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="tebakan model", ylabel="kelas asli", title=title)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ----------------------------------------------------------------- gambar
def denormalize(images, mean, std):
    """(B, 3, H, W) ternormalisasi -> (B, H, W, 3) dalam rentang 0..1 untuk ditampilkan."""
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    images = images.cpu() * std + mean
    return images.clamp(0, 1).permute(0, 2, 3, 1).numpy()


def show_batch(loader, classes, mean, std, n=16, title="Contoh data"):
    images, labels = next(iter(loader))
    images = denormalize(images[:n], mean, std)
    cols = 8
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, img, lab in zip(np.ravel(axes), images, labels[:n]):
        ax.imshow(img)
        ax.set_title(classes[int(lab)], fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


@torch.no_grad()
def show_predictions(model, loader, classes, mean, std, device, n=16, save_path=None):
    """Tebakan model untuk n gambar pertama; judul merah = tebakan salah."""
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images[:n], labels[:n]
    preds = model(images.to(device)).argmax(dim=1).cpu()
    shown = denormalize(images, mean, std)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 2.0))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, img, y, p in zip(np.ravel(axes), shown, labels, preds):
        ax.imshow(img)
        ok = int(y) == int(p)
        ax.set_title(f"asli: {classes[int(y)]}\ntebak: {classes[int(p)]}", fontsize=8,
                     color="green" if ok else "red")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
