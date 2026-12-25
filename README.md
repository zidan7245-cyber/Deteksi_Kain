# Sistem Identifikasi Tekstur Bahan Kain pada Pakaian Secara Real-Time Menggunakan Kamera Webcam dengan Metode GLCM dan KNN

Proyek Computer Vision untuk mengidentifikasi jenis bahan kain pada pakaian secara *real-time* melalui kamera webcam menggunakan ekstraksi fitur tekstur **Gray-Level Co-occurrence Matrix (GLCM)** dan klasifikasi **K-Nearest Neighbors (KNN)**.

## Daftar File Utama

- `1_ambil_data.py` — Mengambil foto sampel tekstur kain melalui kamera webcam ke folder `dataset/`.
- `4_impor_dataset.py` — Mengimpor dataset kain eksternal (misalnya *TextileClass-7*) ke folder `dataset/` dalam ukuran seragam `200x200` piksel.
- `2_latih_model.py` — Mengekstrak 6 fitur tekstur GLCM (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM`), melatih model KNN, serta menyimpan model dan bukti evaluasi (`fitur_glcm.csv`, `model_knn.pkl`, `scaler.pkl`, `hasil_evaluasi.txt`, `confusion_matrix.png`).
- `3_deteksi_realtime.py` — Menjalankan deteksi tekstur kain secara *real-time* lewat webcam lengkap dengan penyaring non-kain, tingkat keyakinan, 3 kandidat teratas, dan keterangan perawatan bahan kain.
- `SUMBER_DATASET.md` — Catatan sumber dataset dan alur data proyek.

## Cara Instalasi & Menjalankan

1. **Buat dan aktifkan virtual environment, lalu pasang library:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **(Opsional) Tambah foto dataset lewat webcam:**
   ```powershell
   python 1_ambil_data.py
   ```

3. **Latih model GLCM + KNN:**
   ```powershell
   python 2_latih_model.py
   ```

4. **Jalankan deteksi kain real-time:**
   ```powershell
   python 3_deteksi_realtime.py
   ```
   Arahkan permukaan kain/pakaian ke dalam kotak bidik di layar. Tekan **`q`** untuk keluar.
