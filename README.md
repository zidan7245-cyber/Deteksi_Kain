# Sistem Identifikasi Tekstur Bahan Kain pada Pakaian Secara Real-Time Menggunakan Kamera Webcam dengan Metode GLCM dan KNN

Proyek Computer Vision untuk mengidentifikasi jenis bahan kain pada pakaian secara *real-time* melalui kamera webcam menggunakan ekstraksi fitur tekstur **Gray-Level Co-occurrence Matrix (GLCM) multi-jarak (18 fitur)** dan klasifikasi **K-Nearest Neighbors (KNN)** dengan pembobotan jarak (*distance-weighted*).

## Kelas Kain yang Didukung (Dataset TextileClass-7)

Model saat ini dilatih pada **1.485 citra kain** dari 7 kelas:
`cotton`, `cotton_mixed`, `denim`, `polyester`, `silk`, `viscose`, dan `wool` (akurasi pengujian **54,55%** pada `K = 7`, dengan recall tertinggi pada `denim` sebesar **91%**).

## Daftar File Utama

- `utils_glcm.py` — Modul terpusat ekstraksi 18 fitur GLCM (6 properti × 3 jarak piksel `d = 1, 3, 5` pada 4 sudut `0°, 45°, 90°, 135°`).
- `1_ambil_data.py` — Mengambil foto sampel tekstur kain lewat kamera webcam ke folder `dataset/`.
- `4_impor_dataset.py` — Mengimpor dataset kain eksternal (seperti *TextileClass-7*) ke folder `dataset/` dalam ukuran seragam `200×200` piksel.
- `2_latih_model.py` — Melatih model KNN, memilih nilai `K` terbaik, serta menyimpan `fitur_glcm.csv`, `model_knn.pkl`, `scaler.pkl`, `hasil_evaluasi.txt`, dan `confusion_matrix.png`.
- `3_deteksi_realtime.py` — Menjalankan deteksi kain *real-time* lewat webcam dengan penyaring non-kain, tingkat keyakinan, 3 kandidat teratas, dan keterangan perawatan bahan kain.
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
   .\.venv\Scripts\python.exe 1_ambil_data.py
   ```

3. **Latih model GLCM + KNN:**
   ```powershell
   .\.venv\Scripts\python.exe 2_latih_model.py
   ```

4. **Jalankan deteksi kain real-time:**
   ```powershell
   .\.venv\Scripts\python.exe 3_deteksi_realtime.py
   ```

### Kontrol Tombol di Jendela Kamera
- **`SPACE`** — Jeda / lanjutkan layar (berguna saat presentasi).
- **`S`** — Simpan tangkapan layar bukti deteksi ke folder `hasil_deteksi/`.
- **`Q`** atau klik tombol **`X`** — Keluar dari program.
