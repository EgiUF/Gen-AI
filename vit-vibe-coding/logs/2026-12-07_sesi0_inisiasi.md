# LOG INTERAKSI LLM - KELOMPOK [Nama Kelompok]

- **Tanggal Sesi:** 07/12/2026
- **Pelaksana:** [Anggota 1 - Prompt Engineer & LLM Navigator]
- **Target Modul:** Pemilihan arsitektur dan kode baseline ViT (config, model, data, training, utilitas, notebook)
- **Tautan Sesi Chat:** [share link percakapan ini]

## KRONOLOGI PROMPT & RESPONS

### 1. TAHAP INISIASI (Meminta Kode Awal)
- **Prompt Kelompok:** "bantu mengerjakan tugas tersebut, menurutmu mana yang termasuk ringan dan memliki resiko rendah?" (dengan lampiran PDF panduan proyek), lalu "aku Ambil ViT".
- **Alasan Khusus:** [sesuaikan] Kelompok ingin memilih model yang bisa dilatih di Colab gratis dan risikonya kecil sebelum menulis kode.
- **Output Model:**
  - Peringkat model dari panduan berdasarkan beban komputasi dan risiko; cGAN, ViT, dan Mini-GPT dinilai paling aman.
  - Setelah ViT dipilih: rencana kerja (pembagian file per anggota, urutan sesi dan prompt, rencana eksperimen E0–E7).
  - Kode baseline: `PatchEmbedding` (Conv2d kernel 4 stride 4 → 64 patch), `Attention` manual
    (qkv → softmax(QKᵀ/√d)·V), `TransformerBlock` pre-norm, `ViT` dengan token [CLS],
    data loader CIFAR-10 dengan pembagian 45.000/5.000, training loop AdamW + mixed precision,
    checkpoint per epoch, dan pencatatan metrik ke CSV.
  - Bagian yang sengaja ditinggalkan untuk sesi berikutnya: augmentasi (Sesi 2), scheduler dan
    label smoothing (Sesi 3), attention map (Sesi 6).

### 2. TAHAP PENANGANAN EROR / DEBUGGING
- **Pesan Eror dari Notebook:** [diisi saat baseline pertama kali dijalankan di Colab]
- **Prompt Perbaikan ke LLM:** [...]
- **Analisis & Solusi Kelompok:** [...]

### 3. TAHAP OPTIMASI
- **Perubahan:** belum ada (ini baseline E0).
- **Metrik:** [isi akurasi validasi terbaik E0 dan waktu per epoch setelah dijalankan]
