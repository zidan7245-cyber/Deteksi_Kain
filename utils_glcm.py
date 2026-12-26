"""
Modul ekstraksi fitur tekstur GLCM (Gray-Level Co-occurrence Matrix).
Dipakai bersama oleh 2_latih_model.py dan 3_deteksi_realtime.py agar rumus
ekstraksi fitur saat pelatihan dan deteksi real-time selalu identik.
"""
import numpy as np
from skimage.feature import graycomatrix, graycoprops

JARAK_GLCM = [1, 3, 5]
SUDUT_GLCM = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
FITUR_DASAR = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
KOLOM_GLCM = [f"{prop}_d{d}" for prop in FITUR_DASAR for d in JARAK_GLCM]


def ekstrak_glcm(gambar_gray):
    """
    Ekstrak 18 fitur GLCM (6 properti x 3 jarak piksel: 1, 3, 5)
    dirata-ratakan pada 4 sudut (0, 45, 90, 135 derajat).
    """
    img_q = (gambar_gray // 8).astype(np.uint8)  # kuantisasi 256 -> 32 level
    glcm = graycomatrix(
        img_q,
        distances=JARAK_GLCM,
        angles=SUDUT_GLCM,
        levels=32,
        symmetric=True,
        normed=True,
    )
    hasil = []
    for prop in FITUR_DASAR:
        nilai = graycoprops(glcm, prop)  # shape: (len(JARAK_GLCM), len(SUDUT_GLCM))
        hasil.extend(nilai.mean(axis=1).tolist())
    return hasil


def ringkasan_glcm_d1(fitur_18):
    """Ambil 6 nilai GLCM utama (jarak d=1) untuk ditampilkan ringkas di layar."""
    langkah = len(JARAK_GLCM)
    return [(FITUR_DASAR[i], fitur_18[i * langkah]) for i in range(len(FITUR_DASAR))]
