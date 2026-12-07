"""Data pipeline CIFAR-10.

Pemilik file: Anggota 2.
Pembagian data: 45.000 latih, 5.000 validasi (diambil dari set latih asli),
10.000 uji (hanya dipakai sekali untuk konfigurasi final).
"""
from collections import Counter

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision import transforms as T

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CLASSES = ("pesawat", "mobil", "burung", "kucing", "rusa",
           "anjing", "katak", "kuda", "kapal", "truk")


def build_transforms(train: bool, augment: bool = False):
    steps = []
    if train and augment:
        # Sesi 2 (Anggota 2): augmentasi khusus data latih.
        # ViT tidak punya bias lokal seperti CNN, jadi variasi posisi dan arah membantu generalisasi.
        steps += [
            # tambah 4 piksel di tiap sisi (pantulan tepi, bukan hitam), lalu potong acak 32x32:
            # objek bergeser hingga 4 piksel = satu ukuran patch, sehingga isi tiap patch berubah
            T.RandomCrop(32, padding=4, padding_mode="reflect"),
            # cermin kiri-kanan; aman untuk semua kelas CIFAR-10 (mobil dari kiri/kanan tetap mobil)
            T.RandomHorizontalFlip(p=0.5),
        ]
    steps += [
        T.ToTensor(),                              # (32, 32, 3) uint8 -> (3, 32, 32) float 0..1
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),    # rata-rata ~0, simpangan ~1 per channel
    ]
    return T.Compose(steps)


def get_dataloaders(data_dir="./data", batch_size=128, val_size=5000, augment=False,
                    num_workers=2, seed=42):
    """Mengembalikan (train_loader, val_loader, test_loader).

    Dua objek dataset latih dibuat agar data validasi TIDAK ikut teraugmentasi.
    """
    train_full = datasets.CIFAR10(data_dir, train=True, download=True,
                                  transform=build_transforms(train=True, augment=augment))
    val_full = datasets.CIFAR10(data_dir, train=True, download=False,
                                transform=build_transforms(train=False))
    test_set = datasets.CIFAR10(data_dir, train=False, download=True,
                                transform=build_transforms(train=False))

    generator = torch.Generator().manual_seed(seed)     # pembagian sama di setiap eksperimen
    indices = torch.randperm(len(train_full), generator=generator).tolist()
    val_idx, train_idx = indices[:val_size], indices[val_size:]
    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size * 2, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size * 2, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def compute_mean_std(data_dir="./data"):
    """Verifikasi CIFAR10_MEAN/STD: hitung ulang mean & std per channel dari 50.000 gambar latih."""
    raw = datasets.CIFAR10(data_dir, train=True, download=True, transform=T.ToTensor())
    loader = DataLoader(raw, batch_size=1000, shuffle=False)
    total, sum_, sum_sq = 0, torch.zeros(3), torch.zeros(3)
    for images, _ in loader:
        total += images.numel() // 3
        sum_ += images.sum(dim=(0, 2, 3))
        sum_sq += (images ** 2).sum(dim=(0, 2, 3))
    mean = sum_ / total
    std = (sum_sq / total - mean ** 2).sqrt()
    print("mean hitung:", [round(m, 4) for m in mean.tolist()], "| konstanta:", CIFAR10_MEAN)
    print("std  hitung:", [round(s, 4) for s in std.tolist()], "| konstanta:", CIFAR10_STD)
    return mean.tolist(), std.tolist()


def check_batch(loader, classes=CLASSES):
    """Cetak shape, tipe, rentang nilai, dan sebaran label satu batch."""
    images, labels = next(iter(loader))
    print(f"images : {tuple(images.shape)}  dtype={images.dtype}")
    print(f"nilai  : min={images.min():.3f}  max={images.max():.3f}  mean={images.mean():.3f}")
    print(f"labels : {tuple(labels.shape)}  dtype={labels.dtype}")
    counts = Counter(labels.tolist())
    print("sebaran:", {classes[k]: v for k, v in sorted(counts.items())})
    return images, labels
