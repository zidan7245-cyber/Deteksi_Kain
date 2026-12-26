import os
import sys
import time
from collections import deque, Counter
import cv2
import numpy as np
import joblib

from utils_glcm import ekstrak_glcm, ringkasan_glcm_d1

# Pastikan file model sudah tersedia sebelum membuka kamera
if not (os.path.exists("model_knn.pkl") and os.path.exists("scaler.pkl")):
    print("Model belum ditemukan! Jalankan dulu: python 2_latih_model.py")
    sys.exit(1)

model = joblib.load("model_knn.pkl")
scaler = joblib.load("scaler.pkl")

# Ambang batas penyaring non-kain (dikalibrasi untuk model GLCM 18 fitur)
JARAK_MAKS = 1.45   # jarak maksimum ke tetangga terdekat di dataset
MIN_CONF = 0.40     # keyakinan minimum KNN (40%)
STD_MIN = 5.0       # terlalu polos / gelap (tembok kosong / lensa tertutup)
KULIT_MAKS = 0.35   # rasio warna kulit maksimum di area inti kotak (cegah wajah / tangan)

JUDUL_JENDELA = "Identifikasi Tekstur Kain (GLCM + KNN)"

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


def gambar_label_kotak(img, x1, y1, x2, teks, warna):
    """Gambar pita label di atas kotak yang lebarnya menyesuaikan teks agar tidak terpotong."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(teks, font, 0.52, 2)
    lebar_pita = max(x2 - x1, tw + 16)
    x_akhir = min(img.shape[1] - 2, x1 + lebar_pita)
    y_atas = max(2, y1 - th - 14)
    cv2.rectangle(img, (x1, y_atas), (x_akhir, y1), warna, -1)
    cv2.putText(img, teks, (x1 + 8, y1 - 7), font, 0.52, (0, 0, 0), 2)


def buat_panel(lebar, label, conf, fitur, top3, alasan_tolak=None, jeda=False, notif=""):
    """Panel keterangan lengkap, top-3 kandidat, nilai GLCM, dan panduan tombol."""
    tinggi = 258
    panel = np.full((tinggi, lebar, 3), 30, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if alasan_tolak:
        cv2.putText(panel, "BUKAN KAIN / TIDAK TERDETEKSI", (12, 30), font, 0.70, (0, 140, 255), 2)
        cv2.putText(panel, f"Alasan: {alasan_tolak}", (12, 56), font, 0.50, (200, 200, 200), 1)
        cv2.line(panel, (12, 68), (lebar - 12, 68), (80, 80, 80), 1)
        cv2.putText(panel, "Tips: Posisikan kain/baju tepat di dalam kotak bidik", (12, 98), font, 0.48, (255, 255, 255), 1)
        cv2.putText(panel, "dan pastikan tidak ada wajah/kulit di tengah kotak.", (12, 124), font, 0.48, (255, 255, 255), 1)
    else:
        nama, baris = KETERANGAN.get(label.lower(), (label.upper(), TIDAK_ADA[1]))
        status_jeda = " [JEDA]" if jeda else ""
        cv2.putText(panel, f"TERDETEKSI: {nama}{status_jeda}", (12, 28), font, 0.68, (0, 255, 0), 2)
        cv2.putText(panel, f"Keyakinan: {conf * 100:.0f}%", (12, 52), font, 0.52, (0, 255, 255), 1)
        cv2.line(panel, (12, 62), (lebar - 12, 62), (80, 80, 80), 1)

        y = 84
        for teks in baris:
            cv2.putText(panel, teks, (12, y), font, 0.47, (255, 255, 255), 1)
            y += 22

        top_teks = " | ".join(f"{k}: {p * 100:.0f}%" for k, p in top3 if p > 0)
        cv2.putText(panel, "Kandidat: " + top_teks, (12, tinggi - 56), font, 0.43, (130, 220, 255), 1)
        ringkas = "  ".join(f"{n[:5]}={v:.2f}" for n, v in ringkasan_glcm_d1(fitur))
        cv2.putText(panel, "GLCM(d=1): " + ringkas, (12, tinggi - 35), font, 0.39, (170, 170, 170), 1)

    # Bar panduan kontrol di bagian paling bawah
    cv2.rectangle(panel, (0, tinggi - 26), (lebar, tinggi), (20, 20, 20), -1)
    teks_bawah = notif if notif else "[SPACE] Jeda/Lanjut  |  [S] Simpan Bukti  |  [Q] Keluar"
    warna_bawah = (0, 255, 180) if notif else (190, 190, 190)
    cv2.putText(panel, teks_bawah, (12, tinggi - 8), font, 0.43, warna_bawah, 1)
    return panel


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera tidak terdeteksi! Pastikan webcam terhubung dan tidak dipakai aplikasi lain.")
    sys.exit(1)

ukuran_roi = 150
riwayat = deque(maxlen=7)
jeda = False
tampilan_terakhir = None
notif_teks = ""
notif_hingga = 0.0

print("Deteksi real-time berjalan.")
print("Kontrol: [SPACE] Jeda/Lanjut | [S] Simpan Bukti Foto | [Q] Keluar")

while True:
    if not jeda:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera!")
            break

        frame = cv2.flip(frame, 1)  # mirror agar arah gerakan natural saat presentasi
        h, w, _ = frame.shape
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
        gambar_label_kotak(frame, x1, y1, x2, teks_kotak, warna_kotak)

        notif_aktif = notif_teks if time.time() < notif_hingga else ""
        panel = buat_panel(w, hasil_stabil, conf_stabil, fitur, top3, alasan, jeda=False, notif=notif_aktif)
        tampilan_terakhir = np.vstack([frame, panel])

    if tampilan_terakhir is not None:
        cv2.imshow(JUDUL_JENDELA, tampilan_terakhir)

    tombol = cv2.waitKey(1) & 0xFF
    if tombol in (ord('q'), ord('Q')):
        break
    elif tombol == ord(' '):
        jeda = not jeda
        if jeda and tampilan_terakhir is not None:
            cv2.putText(tampilan_terakhir, "JEDA - Tekan [SPACE] untuk lanjut", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    elif tombol in (ord('s'), ord('S')) and tampilan_terakhir is not None:
        os.makedirs("hasil_deteksi", exist_ok=True)
        nama_bukti = os.path.join("hasil_deteksi", f"deteksi_{time.strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(nama_bukti, tampilan_terakhir)
        print(f"Bukti deteksi tersimpan: {nama_bukti}")
        notif_teks = f"Bukti tersimpan: {nama_bukti}"
        notif_hingga = time.time() + 2.5
    elif cv2.getWindowProperty(JUDUL_JENDELA, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
