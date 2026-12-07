# LOG INTERAKSI LLM - KELOMPOK [Nama Kelompok]

- **Tanggal Sesi:** 07/12/2026
- **Pelaksana:** Anggota 2 - Data Pipeline & Preprocessing Engineer
- **Target Modul:** `src/data.py` — augmentasi data latih (TODO Sesi 2, untuk eksperimen E1) dan verifikasi normalisasi
- **Tautan Sesi Chat:** [share link percakapan ini]

## KRONOLOGI PROMPT & RESPONS

### 1. TAHAP INISIASI (Meminta Kode Awal)
- **Prompt Kelompok:** "Saya dengan kelompok saya ingin membuat model ... dengan pilihan model ViT lalu dengan ketentuan pada pdf ini, tugas saya adalah sebagai Anggota 2" (dengan lampiran PDF panduan), lalu
  "datanya dulu darimana? apakah ada rekomendasi untuk dataset nya?" dan "kebetulan kita pake notebook colab".
- **Alasan Khusus:** [sesuaikan] Memahami dulu tanggung jawab Anggota 2 dan memilih dataset yang realistis
  untuk ViT dari nol di Colab gratis.
- **Output Model:**
  - Rekomendasi dataset: CIFAR-10 bila memakai GPU Colab, Fashion-MNIST bila hanya CPU. ViT dari nol butuh data
    banyak karena tidak punya bias lokal seperti CNN.
  - Pipeline awal mandiri (`data_pipeline.py` lalu notebook `ViT_Data_Pipeline.ipynb`): augmentasi, mean/std dihitung
    dari data latih, pemisahan validasi tanpa augmentasi, `patchify` untuk cek shape `(B, 64, 48)`.

### 2. TAHAP INTEGRASI DENGAN KODE KETUA
- **Prompt Kelompok:** "bagaimana dengan arsitektur yang dikirim oleh anggota 1?" (dengan lampiran repo `vit-vibe-coding.zip`)
- **Analisis:**
  - Shape cocok: data `(B, 3, 32, 32)` → `PatchEmbedding` (Conv2d kernel 4 stride 4) → `(B, 64, 192)` → +[CLS] = 65 token → logits `(B, 10)`.
  - `get_dataloaders` dari Ketua sudah memisahkan validasi tanpa augmentasi (dua objek dataset), sama dengan pendekatan pipeline awal.
  - Keputusan: memakai struktur repo Ketua; pipeline mandiri tidak dipakai agar kode tidak dobel.
- **Perubahan di `src/data.py`:**
  - `build_transforms`: `RandomCrop(32, padding=4, padding_mode="reflect")` + `RandomHorizontalFlip(p=0.5)`, hanya untuk data latih.
    Padding 4 piksel = satu ukuran patch, sehingga isi tiap patch ikut bervariasi.
  - `compute_mean_std()`: menghitung ulang mean/std dari 50.000 gambar latih untuk memverifikasi konstanta `CIFAR10_MEAN/STD`.
- **Uji:** satu epoch dengan `augment=True` berjalan tanpa eror; transform latih acak di tiap panggilan, transform validasi tetap.

### 3. TAHAP PENANGANAN EROR / DEBUGGING
- **Pesan Eror dari Notebook:** sebelum Sesi 2, `Config(augment=True)` berhenti dengan
  `NotImplementedError: Augmentasi belum dibuat: kerjakan TODO Sesi 2 di src/data.py` (disengaja oleh Ketua).
- **Prompt Perbaikan ke LLM:** [isi bila muncul eror saat dijalankan di Colab]
- **Analisis & Solusi Kelompok:** TODO diisi; eror tidak muncul lagi pada uji `augment=True`.

- **Eror di Colab (07/12/2026):**
  - Pesan eror: `ModuleNotFoundError: No module named 'imp'` pada `%load_ext autoreload` (cell import `main.ipynb`).
  - Analisis: Colab kini memakai Python 3.13; ekstensi autoreload IPython versi Colab masih memanggil modul `imp`
    yang sudah dihapus sejak Python 3.12. Bukan kesalahan kode kelompok.
  - Solusi: `%load_ext autoreload` / `%autoreload 2` dibungkus `try/except ModuleNotFoundError`. Konsekuensi:
    setelah mengubah `src/*.py`, runtime perlu di-restart.

### 4. TAHAP OPTIMASI
- **Perubahan:** E1 = E0 + `augment=True` (semua hyperparameter lain sama, 30 epoch, seed 42, GPU T4).
- **Metrik (data validasi, 5.000 gambar):**

  | | E0_baseline | E1_augmentasi |
  |---|---|---|
  | Val acc terbaik | 71,60% (epoch 30) | 74,80% (epoch 27) |
  | Train acc epoch 30 | 77,30% | 72,80% |
  | Selisih train − val (epoch 30) | +5,7 poin | −1,6 poin |
  | Val loss epoch 30 | 0,828 | 0,723 |
  | Waktu per epoch | ~23 s | ~35–40 s |

- **Per kelas (val acc):** naik di sebagian besar kelas (anjing 55,3→70,0%, rusa 65,7→78,1%, truk 74,1→85,5%,
  burung 55,0→61,3%, pesawat 80,9→86,0%); turun pada kucing (58,4→41,6%; 136 kucing ditebak anjing) dan kapal (83,6→77,9%; sering tertukar dengan pesawat).
- **Analisis:**
  - E0 mulai overfitting: train loss terus turun (0,63) sementara val loss mendatar sejak sekitar epoch 20.
  - E1 tidak overfitting (kurva latih dan validasi berimpit) dan val loss masih turun di epoch 30,
    sehingga kenaikan +3,2 poin kemungkinan belum maksimal; E1 diduga masih bisa naik dengan training lebih lama atau scheduler (E2).
  - Keterbatasan: masing-masing hanya satu run dengan satu seed.
  - Biaya: augmentasi menambah waktu per epoch sekitar 60% (proses crop/flip di CPU).
