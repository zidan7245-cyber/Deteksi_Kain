import cv2
import os
import sys

# Contoh nama kelas yang sesuai dengan KETERANGAN di 3_deteksi_realtime.py:
# cotton, cotton_mixed, denim, polyester, silk, viscose, wool, knitted
nama_kain = input("Masukkan nama jenis kain (misal: cotton, denim, knitted): ").strip().lower().replace(" ", "_")
if not nama_kain:
    print("Nama kain tidak boleh kosong!")
    sys.exit(1)

folder_simpan = os.path.join("dataset", nama_kain)
os.makedirs(folder_simpan, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera tidak terdeteksi! Pastikan webcam terhubung dan tidak dipakai aplikasi lain.")
    sys.exit(1)

jumlah_foto = len([f for f in os.listdir(folder_simpan) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
ukuran_roi = 200  # Kotak fokus 200x200 piksel
JUDUL_JENDELA = "Ambil Dataset Kain"

print(f"Folder tujuan : {folder_simpan}")
print("Arahkan kain ke dalam kotak hijau hingga penuh.")
print("Tekan [S] untuk simpan foto | Tekan [Q] untuk selesai.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari kamera!")
        break

    frame = cv2.flip(frame, 1)  # mirror agar arah gerakan natural
    h, w, _ = frame.shape
    x1, y1 = (w - ukuran_roi) // 2, (h - ukuran_roi) // 2
    x2, y2 = x1 + ukuran_roi, y1 + ukuran_roi

    tampilan = frame.copy()
    cv2.rectangle(tampilan, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.rectangle(tampilan, (0, 0), (w, 42), (30, 30, 30), -1)
    cv2.putText(tampilan, f"Kelas: {nama_kain} | Tersimpan: {jumlah_foto} foto", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.rectangle(tampilan, (0, h - 36), (w, h), (30, 30, 30), -1)
    cv2.putText(tampilan, "Tekan [S] Simpan Foto  |  [Q] Keluar", (12, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow(JUDUL_JENDELA, tampilan)
    tombol = cv2.waitKey(1) & 0xFF

    if tombol in (ord('s'), ord('S')):
        roi = frame[y1:y2, x1:x2]
        jumlah_foto += 1
        nama_file = os.path.join(folder_simpan, f"{nama_kain}_{jumlah_foto}.jpg")
        cv2.imwrite(nama_file, roi)
        print(f"Tersimpan: {nama_file}")
    elif tombol in (ord('q'), ord('Q')):
        break
    elif cv2.getWindowProperty(JUDUL_JENDELA, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
