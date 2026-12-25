"""
Impor dataset kain hasil unduhan (misal TextileClass-7 dari Mendeley) ke folder dataset/.

Cara pakai:
    python 4_impor_dataset.py "C:\\path\\ke\\folder\\hasil_ekstrak" [jumlah_maks_per_kelas]

Skrip mencari subfolder bernama cotton / denim / silk / wool / polyester / viscose
(di kedalaman berapa pun), lalu menyalin fotonya ke dataset/<kelas>/ dalam ukuran
200x200 (crop tengah) supaya seragam dengan kotak ROI webcam.
"""
import os
import sys
import cv2

# nama folder sumber (huruf kecil) -> nama kelas di dataset/ (harus sama dgn kunci KETERANGAN)
PEMETAAN = {
    "cotton": "cotton",
    "denim": "denim",
    "silk": "silk",
    "wool": "wool",
    "polyester": "polyester",
    "viscose": "viscose",
    "cotton mixed": "cotton_mixed",
    "cotton_mixed": "cotton_mixed",
    "knitted": "knitted",
    "knit": "knitted",
}
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def crop_tengah_resize(img, ukuran=200):
    h, w = img.shape[:2]
    sisi = min(h, w)
    y0, x0 = (h - sisi) // 2, (w - sisi) // 2
    return cv2.resize(img[y0:y0 + sisi, x0:x0 + sisi], (ukuran, ukuran))


if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)

sumber = sys.argv[1]
maks = int(sys.argv[2]) if len(sys.argv) > 2 else 100
if not os.path.isdir(sumber):
    print(f"Folder tidak ditemukan: {sumber}")
    sys.exit(1)

total = 0
for akar, subdirs, files in os.walk(sumber):
    nama = os.path.basename(akar).lower()
    if nama not in PEMETAAN:
        continue
    kelas = PEMETAAN[nama]
    tujuan = os.path.join("dataset", kelas)
    os.makedirs(tujuan, exist_ok=True)
    nomor = len(os.listdir(tujuan))
    disalin = 0
    for f in sorted(files):
        if disalin >= maks:
            break
        if not f.lower().endswith(EKSTENSI):
            continue
        img = cv2.imread(os.path.join(akar, f))
        if img is None:
            continue
        nomor += 1
        cv2.imwrite(os.path.join(tujuan, f"{kelas}_{nomor}.jpg"), crop_tengah_resize(img))
        disalin += 1
    total += disalin
    print(f"{kelas}: {disalin} foto disalin dari {akar}")

print(f"\nSelesai. Total {total} foto masuk ke folder dataset/.")
if total == 0:
    print("Tidak ada subfolder bernama cotton/denim/silk/... ditemukan. Cek struktur folder hasil ekstrak.")
