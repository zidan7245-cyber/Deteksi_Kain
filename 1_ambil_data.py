import cv2
import os

# Ganti nama_kain sesuai jenis kain yang mau difoto (misal: denim, katun, rajut, satin)
nama_kain = input("Masukkan nama jenis kain (huruf kecil, tanpa spasi): ").strip().lower()
folder_simpan = os.path.join("dataset", nama_kain)
os.makedirs(folder_simpan, exist_ok=True)

cap = cv2.VideoCapture(0)
jumlah_foto = len(os.listdir(folder_simpan))
ukuran_roi = 200  # Kotak fokus 200x200 piksel

print("Arahkan kain ke dalam kotak hijau.")
print("Tekan [S] untuk simpan foto | Tekan [Q] untuk selesai.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera tidak terdeteksi!")
        break

    h, w, _ = frame.shape
    x1, y1 = (w - ukuran_roi) // 2, (h - ukuran_roi) // 2
    x2, y2 = x1 + ukuran_roi, y1 + ukuran_roi

    tampilan = frame.copy()
    cv2.rectangle(tampilan, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(tampilan, f"Kelas: {nama_kain} | Jumlah: {jumlah_foto}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(tampilan, "Tekan [S] Simpan | [Q] Keluar", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Ambil Dataset Kain", tampilan)
    tombol = cv2.waitKey(1) & 0xFF

    if tombol == ord('s'):
        roi = frame[y1:y2, x1:x2]
        nama_file = os.path.join(folder_simpan, f"{nama_kain}_{jumlah_foto + 1}.jpg")
        cv2.imwrite(nama_file, roi)
        jumlah_foto += 1
        print(f"Tersimpan: {nama_file}")
    elif tombol == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()