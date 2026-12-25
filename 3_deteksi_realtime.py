import cv2
import numpy as np
import joblib
from collections import deque, Counter
from skimage.feature import graycomatrix, graycoprops

# Muat model dan scaler yang sudah dilatih
model = joblib.load("model_knn.pkl")
scaler = joblib.load("scaler.pkl")

# Ambang batas penyaring non-kain (disesuaikan agar baju mudah terdeteksi, wajah/tembok tetap ditolak)
JARAK_MAKS = 0.75   # jarak maksimum ke tetangga terdekat di dataset
MIN_CONF = 0.40     # keyakinan minimum KNN (minimal 2 dari 5 tetangga cocok)
STD_MIN = 5.0       # terlalu polos / gelap (tembok kosong / lensa tertutup)
KULIT_MAKS = 0.35   # rasio warna kulit maksimum di area inti kotak (cegah wajah / tangan)

FITUR_NAMA = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']

# ============================================================
# DATA KETERANGAN KAIN
# Kunci = nama folder di dataset/ (huruf kecil).
# ============================================================
KETERANGAN = {
    "baju": ("BAJU / KAOS", [
        "Ciri     : tekstur halus-sedang, permukaan rata",
        "Bahan    : umumnya katun / campuran poliester",
        "Cocok    : kaos, kemeja, pakaian sehari-hari",
        "Perawatan: cuci suhu normal, jangan diperas keras"]),
    "celana": ("CELANA", [
        "Ciri     : tekstur lebih padat dan tebal",
        "Bahan    : denim / twill / katun tebal",
        "Cocok    : celana panjang, jeans, rok",
        "Perawatan: cuci dibalik, hindari pemutih"]),
    "baju polo": ("BAJU POLO (PIQUE)", [
        "Ciri     : rajutan pique, pori kecil bertonjolan",
        "Bahan    : katun pique / campuran poliester",
        "Cocok    : kaos polo, seragam",
        "Perawatan: cuci suhu normal, setrika suhu sedang"]),
    "cotton": ("KATUN (COTTON)", [
        "Ciri     : halus, lembut, serat rata",
        "Bahan    : serat alami tanaman kapas",
        "Cocok    : kaos, kemeja, pakaian bayi",
        "Perawatan: menyerap keringat, mudah dicuci, mudah kusut"]),
    "denim": ("DENIM", [
        "Ciri     : kasar, tenunan twill diagonal",
        "Bahan    : katun tebal, kuat dan awet",
        "Cocok    : jeans, jaket, tas",
        "Perawatan: cuci dibalik, jarang dicuci agar warna awet"]),
    "knitted": ("RAJUT (KNITTED)", [
        "Ciri     : pola loop/kaitan benang, elastis",
        "Bahan    : wol / akrilik / katun rajut",
        "Cocok    : sweater, kardigan, kaos kaki",
        "Perawatan: cuci tangan, jemur datar"]),
    "wool": ("WOL (WOOL)", [
        "Ciri     : berbulu halus, tekstur tebal dan hangat",
        "Bahan    : serat alami bulu domba",
        "Cocok    : sweater, jaket, syal, pakaian musim dingin",
        "Perawatan: cuci tangan air dingin, jemur datar"]),
    "polyester": ("POLIESTER", [
        "Ciri     : licin, rata, tidak mudah kusut",
        "Bahan    : serat sintetis dari turunan minyak bumi",
        "Cocok    : pakaian olahraga, jaket, seragam",
        "Perawatan: cepat kering, jangan disetrika suhu tinggi"]),
    "viscose": ("VISKOSA (VISCOSE)", [
        "Ciri     : lembut, jatuh (drape) bagus, agak mengkilap",
        "Bahan    : serat semi-sintetis dari selulosa kayu",
        "Cocok    : blus, gaun, kemeja santai",
        "Perawatan: cuci lembut, mudah menyusut jika terkena panas"]),
    "cotton_mixed": ("KATUN CAMPURAN", [
        "Ciri     : halus, lebih tahan kusut dari katun murni",
        "Bahan    : campuran katun dan serat sintetis",
        "Cocok    : kaos, seragam, pakaian harian",
        "Perawatan: cuci suhu normal, cepat kering"]),
    "silk": ("SUTRA (SILK)", [
        "Ciri     : sangat halus, licin, mengkilap",
        "Bahan    : serat alami kepompong ulat sutra",
        "Cocok    : gaun, kemeja formal, selendang",
        "Perawatan: cuci tangan lembut, jangan diperas"]),
}
TIDAK_ADA = ("(belum ada keterangan)", [
    "Tambahkan jenis kain ini di kamus KETERANGAN",
    "pada file 3_deteksi_realtime.py"])


def ekstrak_glcm(gambar_gray):
    img_q = (gambar_gray // 8).astype(np.uint8)
    sudut = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(img_q, distances=[1], angles=sudut, levels=32, symmetric=True, normed=True)
    return [graycoprops(glcm, prop).mean() for prop in FITUR_NAMA]


def rasio_kulit(roi_bgr):
    """Hitung persentase piksel warna kulit (YCrCb) untuk menyaring wajah/tangan."""
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([60, 133, 77]), np.array([255, 173, 127]))
    return float(np.count_nonzero(mask)) / mask.size


def gambar_sudut_kotak(img, x1, y1, x2, y2, warna):
    """Gambar bingkai siku modern di sekitar area deteksi."""
    p = 24
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 1)
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * p, cy), warna, 3)
        cv2.line(img, (cx, cy), (cx, cy + dy * p), warna, 3)


def buat_panel(lebar, label, conf, fitur, top3, alasan_tolak=None):
    """Panel keterangan lengkap dan top-3 kemungkinan di bawah kamera."""
    tinggi = 235
    panel = np.full((tinggi, lebar, 3), 30, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if alasan_tolak:
        cv2.putText(panel, "BUKAN KAIN / TIDAK TERDETEKSI", (12, 30), font, 0.72, (0, 140, 255), 2)
        cv2.putText(panel, f"Alasan: {alasan_tolak}", (12, 58), font, 0.50, (200, 200, 200), 1)
        cv2.line(panel, (12, 70), (lebar - 12, 70), (80, 80, 80), 1)
        cv2.putText(panel, "Tips: Posisikan kain/baju tepat di dalam kotak", (12, 102), font, 0.50, (255, 255, 255), 1)
        cv2.putText(panel, "dan pastikan tidak ada wajah/kulit di tengah kotak.", (12, 128), font, 0.50, (255, 255, 255), 1)
        return panel

    nama, baris = KETERANGAN.get(label.lower(), (label.upper(), TIDAK_ADA[1]))
    cv2.putText(panel, f"TERDETEKSI: {nama}", (12, 28), font, 0.72, (0, 255, 0), 2)
    cv2.putText(panel, f"Keyakinan: {conf * 100:.0f}%", (12, 52), font, 0.52, (0, 255, 255), 1)
    cv2.line(panel, (12, 62), (lebar - 12, 62), (80, 80, 80), 1)

    y = 84
    for teks in baris:
        cv2.putText(panel, teks, (12, y), font, 0.48, (255, 255, 255), 1)
        y += 23

    top_teks = " | ".join(f"{k}: {p * 100:.0f}%" for k, p in top3 if p > 0)
    cv2.putText(panel, "Kandidat: " + top_teks, (12, tinggi - 34), font, 0.43, (130, 220, 255), 1)
    ringkas = "  ".join(f"{n[:5]}={v:.2f}" for n, v in zip(FITUR_NAMA, fitur))
    cv2.putText(panel, "GLCM: " + ringkas, (12, tinggi - 12), font, 0.40, (170, 170, 170), 1)
    return panel


cap = cv2.VideoCapture(0)
ukuran_roi = 150   # ukuran kotak lebih pas agar mudah terisi penuh oleh baju/kain
riwayat = deque(maxlen=7)

print("Deteksi real-time berjalan. Tekan [Q] untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera tidak terdeteksi!")
        break

    h, w, _ = frame.shape
    # Posisi kotak sedikit ke bawah (+25 px) agar pas di area baju saat duduk di depan laptop
    x1 = (w - ukuran_roi) // 2
    y1 = min(h - ukuran_roi - 10, (h - ukuran_roi) // 2 + 25)
    x2, y2 = x1 + ukuran_roi, y1 + ukuran_roi

    roi_bgr = cv2.resize(frame[y1:y2, x1:x2], (200, 200))
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    fitur = ekstrak_glcm(roi_gray)
    fitur_scaled = scaler.transform([fitur])

    jarak, _ = model.kneighbors(fitur_scaled)
    jarak_rata = float(jarak.mean())
    proba = model.predict_proba(fitur_scaled)[0]
    idx = int(np.argmax(proba))
    conf = float(proba[idx])

    # Cek kulit di area tengah (inti 120x120) agar sedikit leher di pinggir tidak mengganggu
    inti_bgr = roi_bgr[40:160, 40:160]
    if rasio_kulit(inti_bgr) > KULIT_MAKS:
        riwayat.append(("__bukan__", 0.0, "Wajah / kulit terdeteksi di tengah kotak"))
    elif float(np.std(roi_gray)) < STD_MIN:
        riwayat.append(("__bukan__", 0.0, "Permukaan terlalu polos / gelap"))
    elif jarak_rata > JARAK_MAKS:
        riwayat.append(("__bukan__", 0.0, "Objek di luar pola tekstur kain"))
    elif conf < MIN_CONF:
        riwayat.append(("__bukan__", 0.0, "Tekstur belum pasti (dekatkan kain)"))
    else:
        riwayat.append((model.classes_[idx], conf, None))

    hasil_stabil = Counter(r[0] for r in riwayat).most_common(1)[0][0]
    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [(model.classes_[i], float(proba[i])) for i in top3_idx]

    if hasil_stabil == "__bukan__":
        alasan = next((r[2] for r in reversed(riwayat) if r[0] == "__bukan__"), "Bukan kain")
        warna_kotak = (0, 140, 255)
        teks_kotak = "BUKAN KAIN"
        conf_stabil = 0.0
    else:
        alasan = None
        warna_kotak = (0, 255, 0)
        teks_kotak = KETERANGAN.get(hasil_stabil.lower(), (hasil_stabil.upper(), None))[0]
        conf_stabil = float(np.mean([r[1] for r in riwayat if r[0] == hasil_stabil]))

    gambar_sudut_kotak(frame, x1, y1, x2, y2, warna_kotak)
    cv2.rectangle(frame, (x1, y1 - 30), (x2, y1), warna_kotak, -1)
    cv2.putText(frame, teks_kotak[:20], (x1 + 6, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2)

    panel = buat_panel(w, hasil_stabil, conf_stabil, fitur, top3, alasan)
    tampilan = np.vstack([frame, panel])

    cv2.imshow("Identifikasi Tekstur Kain (GLCM + KNN)", tampilan)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
