"""Konfigurasi eksperimen ViT.

Pemilik file: Anggota 1 (Ketua).
Setiap eksperimen (E0, E1, ...) cukup membuat Config baru dengan run_name berbeda,
misalnya: Config(run_name="E1_augmentasi", augment=True).
"""
from dataclasses import asdict, dataclass


@dataclass
class Config:
    run_name: str = "E0_baseline"

    # ---- Data (Anggota 2) ----
    data_dir: str = "./data"
    val_size: int = 5000          # gambar latih yang disisihkan untuk validasi
    batch_size: int = 128
    augment: bool = False         # True -> TODO Sesi 2 di src/data.py
    num_workers: int = 2

    # ---- Model (Anggota 1) ----
    img_size: int = 32
    patch_size: int = 4           # 32/4 = 8 -> 8x8 = 64 patch
    in_chans: int = 3
    num_classes: int = 10
    embed_dim: int = 192
    depth: int = 6
    num_heads: int = 3            # 192 / 3 = 64 dimensi per head
    mlp_dim: int = 384
    dropout: float = 0.1

    # ---- Training (Anggota 3) ----
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 0.05
    scheduler: str = "constant"   # "warmup_cosine" -> TODO Sesi 3 di src/train.py
    warmup_epochs: int = 5
    label_smoothing: float = 0.0  # > 0 -> TODO Sesi 3 di src/train.py
    grad_clip: float = 1.0        # 0 = tanpa gradient clipping
    use_amp: bool = True          # mixed precision, hanya aktif di GPU
    seed: int = 42

    # ---- Penyimpanan ----
    results_dir: str = "./results"
    resume: bool = True           # lanjutkan dari last.pt bila sesi Colab terputus

    def to_dict(self):
        return asdict(self)
