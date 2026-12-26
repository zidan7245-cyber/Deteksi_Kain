import os
import sys
import cv2
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils_glcm import ekstrak_glcm, KOLOM_GLCM

folder_dataset = "dataset"
if not os.path.isdir(folder_dataset):
    print("Folder 'dataset/' belum ada. Ambil data dulu dengan 1_ambil_data.py atau 4_impor_dataset.py.")
    sys.exit(1)

data = []
label = []

print("Sedang mengekstrak 18 fitur GLCM (multi-jarak d=1,3,5) dari dataset...")
for kelas in sorted(os.listdir(folder_dataset)):
    path_kelas = os.path.join(folder_dataset, kelas)
    if not os.path.isdir(path_kelas):
        continue
    for file_img in sorted(os.listdir(path_kelas)):
        path_img = os.path.join(path_kelas, file_img)
        img = cv2.imread(path_img, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (200, 200))
        fitur = ekstrak_glcm(img)
        data.append(fitur)
        label.append(kelas)

if len(set(label)) < 2:
    print("Dataset minimal harus memiliki 2 jenis kain berbeda agar model bisa dilatih.")
    sys.exit(1)

# Simpan ke CSV (berguna untuk lampiran / bukti di laporan)
df = pd.DataFrame(data, columns=KOLOM_GLCM)
df['label'] = label
df.to_csv("fitur_glcm.csv", index=False)
print(f"Total data diproses: {len(df)} gambar ({len(set(label))} kelas). Tersimpan di fitur_glcm.csv\n")

# Bagi data 80% Latih, 20% Uji
X = df[KOLOM_GLCM].values
y = df['label'].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalisasi fitur (wajib untuk KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Uji beberapa nilai K dengan pembobotan jarak (tetangga lebih dekat lebih berpengaruh)
model_terbaik = None
akurasi_terbaik = 0.0
k_terbaik = 3
kandidat_k = [k for k in [3, 5, 7, 9, 11] if k <= len(X_train)]

print("=== HASIL PENGUJIAN NILAI K (GLCM Multi-Jarak + KNN Distance-Weighted) ===")
hasil_uji_k = []
for k in kandidat_k:
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance', metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    baris = f"K = {k:2d} -> Akurasi: {acc * 100:.2f}%"
    print(baris)
    hasil_uji_k.append(baris)
    if acc > akurasi_terbaik:
        akurasi_terbaik = acc
        model_terbaik = knn
        k_terbaik = k

print(f"\nModel terbaik: K = {k_terbaik} (Akurasi {akurasi_terbaik * 100:.2f}%)")
pred_terbaik = model_terbaik.predict(X_test_scaled)
laporan = classification_report(y_test, pred_terbaik)
kelas_urut = sorted(set(y))
cm = confusion_matrix(y_test, pred_terbaik, labels=kelas_urut)

print("\n=== CLASSIFICATION REPORT ===")
print(laporan)
print("=== CONFUSION MATRIX ===")
print(cm)

# Simpan model dan scaler
joblib.dump(model_terbaik, "model_knn.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel berhasil disimpan sebagai model_knn.pkl dan scaler.pkl!")

# ============================================================
# SIMPAN BUKTI UNTUK LAPORAN / PRESENTASI
# ============================================================
jumlah_per_kelas = df['label'].value_counts().to_string()
with open("hasil_evaluasi.txt", "w", encoding="utf-8") as f:
    f.write("HASIL EVALUASI IDENTIFIKASI TEKSTUR KAIN (GLCM Multi-Jarak + KNN)\n")
    f.write("=" * 65 + "\n\n")
    f.write(f"Jumlah fitur    : {len(KOLOM_GLCM)} fitur GLCM (6 properti x 3 jarak: d=1,3,5)\n")
    f.write(f"Total data      : {len(df)} gambar\n")
    f.write(f"Data latih/uji  : {len(X_train)} / {len(X_test)} (80% / 20%)\n")
    f.write(f"Jumlah data per kelas:\n{jumlah_per_kelas}\n\n")
    f.write("PENGUJIAN NILAI K (weights='distance', metric='euclidean')\n")
    f.write("\n".join(hasil_uji_k) + "\n\n")
    f.write(f"Model terbaik   : K = {k_terbaik}\n")
    f.write(f"Akurasi         : {akurasi_terbaik * 100:.2f}%\n\n")
    f.write("CLASSIFICATION REPORT\n")
    f.write(laporan)
    f.write("\nCONFUSION MATRIX (urutan kelas: " + ", ".join(kelas_urut) + ")\n")
    f.write(str(cm) + "\n")
print("Bukti evaluasi tersimpan: hasil_evaluasi.txt")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(kelas_urut)))
    ax.set_yticks(range(len(kelas_urut)))
    ax.set_xticklabels(kelas_urut, rotation=45, ha="right")
    ax.set_yticklabels(kelas_urut)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(f"Confusion Matrix (GLCM 18 Fitur + KNN, K={k_terbaik}, Akurasi {akurasi_terbaik * 100:.1f}%)")
    for i in range(len(kelas_urut)):
        for j in range(len(kelas_urut)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Gambar tersimpan: confusion_matrix.png")
except ImportError:
    print("matplotlib belum terpasang, lewati confusion_matrix.png (pip install matplotlib)")
