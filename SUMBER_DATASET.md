# Sumber Dataset Proyek Identifikasi Tekstur Kain (GLCM + KNN)

Dokumen ini mencatat dari mana data berasal, supaya mudah dijelaskan saat presentasi/laporan.

## 1. Dataset utama: TextileClass-7

| Item | Keterangan |
|---|---|
| Nama | TextileClass-7: Dataset for Fabric Material Classification |
| Penyedia | Mendeley Data |
| DOI | 10.17632/m2h53zr39s |
| Halaman | https://data.mendeley.com/datasets/m2h53zr39s/1 |
| File yang diunduh | `Fabric Classification.v2.zip` (±60 MB) |
| Lisensi | CC BY 4.0 (boleh dipakai dengan menyebut sumber) |
| Kelas asli | Cotton, Cotton Mixed, Denim, Polyester, Silk, Viscose, Wool |
| Kondisi foto | Beragam cahaya, sudut, lipatan, dan latar (kondisi dunia nyata) |
| Struktur asli | `train/`, `valid/`, `test/`, masing-masing berisi 7 folder kelas |

### Yang masuk ke proyek ini
Diimpor dengan `4_impor_dataset.py` (maksimal 100 foto dari folder `train`, seluruh folder `valid` dan `test`).
Setiap foto dipotong di tengah (crop) dan diubah ke **200 x 200 piksel** agar sama dengan kotak ROI webcam.

| Kelas di `dataset/` | Jumlah foto |
|---|---|
| cotton | 219 |
| cotton_mixed | 219 |
| denim | 219 |
| polyester | 212 |
| silk | 187 |
| viscose | 212 |
| wool | 217 |
| **Total** | **1485** |

Bukti hitungan ada di `fitur_glcm.csv` (satu baris = satu foto) dan `hasil_evaluasi.txt`.

## 2. Data foto sendiri (webcam)
Diambil dengan `1_ambil_data.py` (kotak hijau 200 x 200). Saat ini baru kelas pakaian
`baju` (15 foto) dan `celana` (16 foto), disimpan di `dataset_cadangan/` dan **tidak dipakai**
dalam pelatihan karena merupakan kategori pakaian, bukan jenis kain.
Kelas `knitted` (rajut) belum ada dan perlu difoto sendiri.

## 3. Dataset lain yang ditemukan (belum dimasukkan)

| Dataset | Isi | Status |
|---|---|---|
| FID, Fabric Image Data (GitHub `rhrobot/Fabric-Image-Data`) | 12.181 foto kain wol, 4 kelas pola: lattice, pattern, solid, stripe | Bukan jenis bahan; file ada di Baidu Pan (butuh akun). Dicatat saja. |
| Open PBR Textile Surface Database / CDATP (Zenodo) | ±400 tekstil resolusi tinggi | Belum diperiksa isi labelnya |
| `lilCode/FabricsCompositionDataset` (Hugging Face) | Foto kain dengan label komposisi serat | Belum diperiksa, label bukan kelas tunggal |
| `hdtech/woven_fabric_textures_dataset` (Hugging Face) | Tekstur kain tenun (zip) | Belum diperiksa isi kelasnya |
| Kaggle "fabric texture classification" | Beragam | Perlu login Kaggle |

Dataset di atas hanya kandidat yang saya temukan lewat pencarian; isinya belum diverifikasi kecuali FID dan TextileClass-7.

## 4. Alur data (untuk dijelaskan saat presentasi)

```
Mendeley (TextileClass-7)  ->  4_impor_dataset.py  ->  dataset/<kelas>/*.jpg (200x200)
Webcam (1_ambil_data.py)   ->  dataset/<kelas>/*.jpg
dataset/  ->  2_latih_model.py  ->  fitur_glcm.csv + model_knn.pkl + scaler.pkl
                                   hasil_evaluasi.txt + confusion_matrix.png
model + webcam  ->  3_deteksi_realtime.py  ->  nama kain + keterangan di layar
```

## 5. Sitasi
Cantumkan di daftar pustaka: *TextileClass-7: Dataset for Fabric Material Classification*,
Mendeley Data, DOI 10.17632/m2h53zr39s (CC BY 4.0). Lengkapi nama penulis dan tahun
dari halaman dataset di atas.
