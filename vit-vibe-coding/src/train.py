"""Training loop, evaluasi, dan checkpoint.

Pemilik file: Anggota 3.
Baseline (E0): AdamW dengan learning rate tetap, tanpa label smoothing.
Sesi 3: mendukung label smoothing dan warmup + cosine learning rate scheduler.
"""
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.utils import HistoryLogger, save_json


def build_criterion(cfg):
    """Membuat Cross Entropy Loss dengan nilai label smoothing dari konfigurasi."""
    smoothing = float(cfg.label_smoothing)
    if not 0.0 <= smoothing <= 1.0:
        raise ValueError(
            f"label_smoothing harus berada di antara 0.0 dan 1.0, didapat {smoothing}"
        )
    return nn.CrossEntropyLoss(label_smoothing=smoothing)


def build_optimizer(model, cfg):
    """AdamW. Bias, LayerNorm, cls_token, dan pos_embed tidak diberi weight decay,
    karena decay pada parameter tersebut cenderung merugikan."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(("cls_token", "pos_embed")):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def build_scheduler(optimizer, cfg, steps_per_epoch):
    """Linear warmup dilanjutkan cosine decay.

    Scheduler dipanggil SETIAP BATCH (bukan setiap epoch) di train_one_epoch.
    """
    if cfg.scheduler == "constant":
        return None

    if cfg.scheduler == "warmup_cosine":
        if steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch harus lebih besar dari 0.")

        total_steps = int(cfg.epochs) * int(steps_per_epoch)
        warmup_steps = int(cfg.warmup_epochs) * int(steps_per_epoch)

        if total_steps <= 0:
            raise ValueError("Total training steps harus lebih besar dari 0.")
        if warmup_steps < 0 or warmup_steps >= total_steps:
            raise ValueError(
                "warmup_epochs harus >= 0 dan lebih kecil dari epochs."
            )

        def lr_lambda(current_step):
            # Linear warmup: dari faktor kecil menuju faktor 1.0.
            if warmup_steps > 0 and current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)

            # Cosine decay: dari faktor 1.0 menuju 0.0.
            decay_steps = total_steps - warmup_steps
            progress = (current_step - warmup_steps) / decay_steps
            progress = min(max(progress, 0.0), 1.0)

            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lr_lambda,
        )

    raise ValueError(f"Scheduler tidak dikenal: {cfg.scheduler}")


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, use_amp,
                    scheduler=None, grad_clip=0.0):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)                    # (B, 10)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)                # kembalikan skala gradien sebelum clipping
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        batch = labels.size(0)
        total_loss += loss.item() * batch
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += batch
    return total_loss / seen, 100.0 * correct / seen


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=False):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        batch = labels.size(0)
        total_loss += loss.item() * batch
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += batch
    return total_loss / seen, 100.0 * correct / seen


@torch.no_grad()
def predict(model, loader, device):
    """Mengembalikan (prediksi, label asli) seluruh loader sebagai tensor di CPU."""
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels)
    return torch.cat(all_preds), torch.cat(all_labels)


def fit(model, train_loader, val_loader, cfg, device):
    """Melatih model sesuai cfg, mencatat metrik ke CSV, dan menyimpan checkpoint.

    File di results/<run_name>/:
      config.json  - konfigurasi eksperimen
      history.csv  - metrik per epoch
      last.pt      - checkpoint terakhir (untuk melanjutkan bila Colab terputus)
      best.pt      - bobot model dengan akurasi validasi terbaik
    """
    run_dir = Path(cfg.results_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg.to_dict(), run_dir / "config.json")

    use_amp = cfg.use_amp and device.type == "cuda"
    criterion = build_criterion(cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logger = HistoryLogger(run_dir / "history.csv")

    start_epoch, best_acc = 0, 0.0
    ckpt_path = run_dir / "last.pt"
    if cfg.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_acc = ckpt["epoch"], ckpt["best_acc"]
        logger.keep_until(start_epoch)
        print(f"Melanjutkan '{cfg.run_name}' dari epoch {start_epoch} (val acc terbaik {best_acc:.2f}%)")
    else:
        logger.reset()

    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler, use_amp, scheduler, cfg.grad_clip
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp)
        elapsed = time.time() - t0

        logger.log({
            "epoch": epoch,
            "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 2),
            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 2),
            "lr": optimizer.param_groups[0]["lr"], "epoch_time_s": round(elapsed, 1),
        })
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), run_dir / "best.pt")
        torch.save({
            "epoch": epoch, "best_acc": best_acc,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
        }, ckpt_path)

        print(f"[{cfg.run_name}] epoch {epoch:3d}/{cfg.epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:5.2f}% | "
              f"val loss {val_loss:.4f} acc {val_acc:5.2f}% | {elapsed:.1f} s")

    print(f"Selesai. Akurasi validasi terbaik: {best_acc:.2f}%  (bobot: {run_dir / 'best.pt'})")
    return logger.read()
