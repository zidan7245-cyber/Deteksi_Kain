import os
import cv2
import numpy as np
import pandas as pd
import joblib
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def ekstrak_glcm(gambar_gray):
    # Kuantisasi 256 level ke 32 level agar proses GLCM cepat dan ringan
    img_q = (gambar_gray // 8).astype(np.uint8)
    sudut = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(img_q, distances=[1], angles=sudut, levels=32, symmetric=True, normed=True)
    
    fitur_nama = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
    hasil = [graycoprops(glcm, prop).mean() for prop in fitur_nama]
    return hasil

data = []
label = []
folder_dataset = "dataset"

print("Sedang mengekstrak fitur GLCM dari dataset...")
for kelas in sorted(os.listdir(folder_dataset)):
    path_kelas = os.path.join(folder_dataset, kelas)
    if not os.path.isdir(path_kelas):
        continue
    for file_img in os.listdir(path_kelas):
        path_img = os.path.join(path_kelas, file_img)
        img = cv2.imread(path_img, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (200, 200))
        fitur = ekstrak_glcm(img)
        data.append(fitur)
        label.append(kelas)

# Simpan ke CSV (berguna untuk lampiran / bukti di artikel)
kolom = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
df = pd.DataFrame(data, columns=kolom)
df['label'] = label
df.to_csv("fitur_glcm.csv", index=False)
print(f"Total data diproses: {len(df)} gambar. Tersimpan di fitur_glcm.csv\n")

# Bagi data 80% Latih, 20% Uji
X = df[kolom].values
y = df['label'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Normalisasi fitur (wajib untuk KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Uji beberapa nilai K untuk mencari yang terbaik
model_terbaik = None
akurasi_terbaik = 0
k_terbaik = 3

print("=== HASIL PENGUJIAN NILAI K ===")
for k in [3, 5, 7, 9]:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    print(f"K = {k} -> Akurasi: {acc * 100:.2f}%")
    if acc > akurasi_terbaik:
        akurasi_terbaik = acc
        model_terbaik = knn
        k_terbaik = k

print(f"\nModel terbaik: K = {k_terbaik} (Akurasi {akurasi_terbaik * 100:.2f}%)")
pred_terbaik = model_terbaik.predict(X_test_scaled)
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, pred_terbaik))
print("=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, pred_terbaik))

# Simpan model dan scaler
joblib.dump(model_terbaik, "model_knn.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel berhasil disimpan sebagai model_knn.pkl dan scaler.pkl!")


# ============================================================
# SIMPAN BUKTI UNTUK LAPORAN / PRESENTASI
# ============================================================
jumlah_per_kelas = df['label'].value_counts().to_string()
with open("hasil_evaluasi.txt", "w", encoding="utf-8") as f:
    f.write("HASIL EVALUASI IDENTIFIKASI TEKSTUR KAIN (GLCM + KNN)\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"Total data      : {len(df)} gambar\n")
    f.write(f"Data latih/uji  : {len(X_train)} / {len(X_test)} (80% / 20%)\n")
    f.write(f"Jumlah data per kelas:\n{jumlah_per_kelas}\n\n")
    f.write(f"Model terbaik   : K = {k_terbaik}\n")
    f.write(f"Akurasi         : {akurasi_terbaik * 100:.2f}%\n\n")
    f.write("CLASSIFICATION REPORT\n")
    f.write(classification_report(y_test, pred_terbaik))
    f.write("\nCONFUSION MATRIX\n")
    f.write(str(confusion_matrix(y_test, pred_terbaik)))
print("Bukti evaluasi tersimpan: hasil_evaluasi.txt")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kelas = sorted(set(y))
    cm = confusion_matrix(y_test, pred_terbaik, labels=kelas)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(kelas)))
    ax.set_yticks(range(len(kelas)))
    ax.set_xticklabels(kelas, rotation=45, ha="right")
    ax.set_yticklabels(kelas)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(f"Confusion Matrix (K={k_terbaik}, Akurasi {akurasi_terbaik * 100:.1f}%)")
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Gambar tersimpan: confusion_matrix.png")
except ImportError:
    print("matplotlib belum terpasang, lewati confusion_matrix.png (pip install matplotlib)")
