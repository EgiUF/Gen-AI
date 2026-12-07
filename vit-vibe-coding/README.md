# ViT Minimalis dari Nol — Klasifikasi CIFAR-10

Proyek kelompok *Vibe Coding Generative AI from Scratch*. Vision Transformer kecil
(sekitar 1,8 juta parameter) yang ditulis sendiri dengan PyTorch, tanpa
`nn.MultiheadAttention`, timm, atau bobot pretrained.

## Struktur

```
vit-vibe-coding/
├── src/
│   ├── config.py   # semua hyperparameter (Anggota 1)
│   ├── model.py    # PatchEmbedding, Attention, MLP, TransformerBlock, ViT (Anggota 1)
│   ├── data.py     # CIFAR-10, normalisasi, augmentasi, data loader (Anggota 2)
│   ├── train.py    # loss, optimizer, scheduler, training loop, checkpoint (Anggota 3)
│   └── utils.py    # seed, pencatatan CSV, grafik, confusion matrix (Anggota 4)
├── notebooks/
│   └── main.ipynb  # menjalankan semuanya di Colab (Anggota 1)
├── logs/           # Log Interaksi LLM, satu file per sesi (Anggota 4)
└── results/        # hasil eksperimen (tidak di-commit; di Colab disimpan ke Google Drive)
```

## Menjalankan di Google Colab

1. Buka `notebooks/main.ipynb` di Colab (File → Open notebook → tab GitHub, atau unggah file).
2. Runtime → Change runtime type → **T4 GPU**.
3. Di sel pertama, isi `REPO_URL` dengan URL repo kelompok.
   Tanpa repo: unggah `vit-vibe-coding.zip` ke `/content` lewat panel Files.
4. Runtime → **Run all**. Baseline E0 (30 epoch) diperkirakan selesai dalam 10–15 menit.

Hasil tiap eksperimen ada di `results/<run_name>/`: `config.json`, `history.csv`,
`kurva.png`, `best.pt`, `last.pt`, dan gambar evaluasi.
Bila Colab terputus, jalankan ulang notebook dengan `run_name` yang sama: training lanjut
dari epoch terakhir.

## Daftar TODO

Kode baseline sudah dapat dijalankan. Bagian berikut sengaja dibiarkan untuk sesi vibe coding
tiap anggota; bila dipakai sebelum dikerjakan, kode berhenti dengan `NotImplementedError`
yang menyebut sesinya.

| Sesi | Anggota | Lokasi | Pekerjaan |
| --- | --- | --- | --- |
| 2 | 2 | `build_transforms` di `src/data.py` | Augmentasi (untuk E1) |
| 3 | 3 | `build_scheduler`, `build_criterion` di `src/train.py` | Warmup + cosine, label smoothing (E2, E3) |
| 4 | 3 | `src/train.py` / notebook | Menjalankan beberapa konfigurasi dan grafik perbandingan (E4–E7) |
| 6 | 1 | `Attention` di `src/model.py` + `src/utils.py` | Menyimpan bobot attention dan menampilkan attention map |

## Alur Git

- Setiap anggota bekerja di branch sendiri, misalnya `data-augmentasi` atau `train-scheduler`.
- Pesan commit menyebut sesi dan perubahannya, misalnya `[Sesi 2] augmentasi random crop + flip (E1)`.
- Sertakan file log sesi di commit yang sama: `logs/2026-12-10_sesi2_augmentasi.md`.
- Ketua menggabungkan ke `main` setelah notebook berhasil *Restart and run all* tanpa eror.
