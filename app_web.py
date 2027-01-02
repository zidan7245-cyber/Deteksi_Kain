import atexit
import os
import threading
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from utils_glcm import ekstrak_glcm, ringkasan_glcm_d1

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_knn.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    raise FileNotFoundError(
        "File model_knn.pkl atau scaler.pkl belum ditemukan. Jalankan 2_latih_model.py terlebih dahulu."
    )

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Ambang batas penyaring non-kain (konsisten dengan 3_deteksi_realtime.py)
JARAK_MAKS = 1.45
MIN_CONF = 0.40
STD_MIN = 5.0
KULIT_MAKS = 0.35

# ============================================================
# BASIS PENGETAHUAN RINCI 7 KELAS KAIN
# ============================================================
INFO_KAIN = {
    "cotton": {
        "nama": "Katun (Cotton)",
        "asal_serat": "Serat alami yang berasal dari biji tanaman kapas (Gossypium). Benangnya dipintal dan ditenun rapat sehingga menghasilkan kain bernapas yang ramah di kulit.",
        "ciri_tekstur": "Permukaan terasa lembut, halus, tidak licin, ketebalan ringan hingga sedang, sangat baik menyerap keringat, dan serat anyamannya tampak rata.",
        "kelebihan": [
            "Adem, menyerap keringat dengan baik, dan nyaman dipakai di iklim tropis.",
            "Aman untuk kulit sensitif serta jarang memicu alergi.",
            "Mudah dicuci dan cukup awet untuk pemakaian harian."
        ],
        "kekurangan": [
            "Cukup mudah kusut setelah dicuci atau dilipat.",
            "Dapat sedikit menyusut jika dicuci menggunakan air panas."
        ],
        "contoh_pakaian": "Kaos harian, kemeja kasual, pakaian bayi, piyama, dan sprei.",
        "perawatan": "Cuci dengan air dingin atau hangat (maks. 40°C), hindari pemutih berlebih, jemur di tempat teduh, dan setrika suhu sedang-tinggi saat kain sedikit lembap."
    },
    "cotton_mixed": {
        "nama": "Katun Campuran (Cotton Mixed)",
        "asal_serat": "Perpaduan serat alami kapas dengan serat sintetis (umumnya poliester atau rayon) untuk menggabungkan kenyamanan katun dengan ketahanan serat buatan.",
        "ciri_tekstur": "Permukaan halus dan rata, terasa sedikit lebih licin dibanding katun murni, ketebalan sedang, daya serap keringat cukup baik, dan jatuhnya lebih rapi.",
        "kelebihan": [
            "Jauh lebih tahan kusut dan lebih cepat kering dibanding katun 100%.",
            "Bentuk pakaian lebih stabil serta tidak mudah melar atau menyusut.",
            "Harga lebih ekonomis dengan daya tahan pemakaian tinggi."
        ],
        "kekurangan": [
            "Daya serap keringat tidak setinggi katun murni.",
            "Bisa terasa agak hangat bila persentase serat sintetisnya tinggi."
        ],
        "contoh_pakaian": "Kaos seragam, kemeja kerja harian, pakaian sekolah, dan kaos olahraga kasual.",
        "perawatan": "Cuci dengan mesin mode normal pada air dingin/suhu ruang, jangan diperas terlalu keras, jemur biasa, dan setrika dengan suhu sedang."
    },
    "denim": {
        "nama": "Denim",
        "asal_serat": "Terbuat dari serat katun tebal yang ditenun menggunakan teknik anyaman twill (kepar) diagonal, biasanya dengan benang lusi berwarna indigo dan pakan berwarna putih.",
        "ciri_tekstur": "Permukaan terasa padat, agak kasar, kuat, dan tebal. Ciri visual utamanya adalah garis tenunan miring (diagonal) yang terlihat jelas saat diamati dekat.",
        "kelebihan": [
            "Sangat kuat, tahan gesekan, dan awet dipakai bertahun-tahun.",
            "Tidak mudah robek serta mempertahankan bentuk potongan dengan baik.",
            "Tampilannya tetap menarik meski warna mulai memudar secara alami."
        ],
        "kekurangan": [
            "Cukup berat dan kurang sejuk jika dipakai terlalu ketat di cuaca panas.",
            "Membutuhkan waktu lebih lama untuk kering setelah dicuci."
        ],
        "contoh_pakaian": "Celana jeans, jaket denim, kemeja kerja berat, rok jeans, dan tas kanvas-denim.",
        "perawatan": "Cuci jarang saja dalam posisi dibalik memakai air dingin agar warna indigo tidak cepat pudar, hindari pemutih, dan jemur tanpa paparan matahari langsung."
    },
    "wool": {
        "nama": "Wol (Wool)",
        "asal_serat": "Serat protein alami yang diperoleh dari pencukuran bulu domba atau hewan berbulu tebal sejenis. Seratnya memiliki kerutan alami yang mampu memerangkap udara hangat.",
        "ciri_tekstur": "Permukaan berbulu halus, terasa empuk, tebal, hangat saat disentuh, elastis, dan memperlihatkan tekstur serat padat atau rajutan yang lembut.",
        "kelebihan": [
            "Menjaga kehangatan tubuh dengan sangat baik di suhu dingin.",
            "Elastis secara alami sehingga tidak mudah kusut.",
            "Tahan lama bila dirawat dengan cara yang benar."
        ],
        "kekurangan": [
            "Bisa terasa sedikit gatal bagi sebagian kulit sensitif jika dipakai langsung.",
            "Mudah menyusut atau menggumpal (felting) bila dicuci air panas atau dikeringkan mesin."
        ],
        "contoh_pakaian": "Sweater, jaket musim dingin, mantel (coat), syal, topi rajut, dan jas formal.",
        "perawatan": "Cuci tangan lembut memakai air dingin dan deterjen khusus wol, jangan diperas atau dipelintir, lalu jemur mendatar (flat dry) agar tidak melar."
    },
    "polyester": {
        "nama": "Poliester (Polyester)",
        "asal_serat": "Serat sintetis buatan manusia yang diproduksi dari polimer turunan minyak bumi (polyethylene terephthalate / PET) melalui proses pemintalan leleh.",
        "ciri_tekstur": "Permukaan licin, rata, ringan hingga sedang, sedikit berkilau pada beberapa jenis tenunan, tidak mudah menyerap air, dan cepat kering.",
        "kelebihan": [
            "Sangat tahan kusut, tidak mudah menyusut, dan warnanya tidak cepat pudar.",
            "Cepat kering sehingga praktis untuk aktivitas padat dan olahraga.",
            "Kuat dan tahan terhadap jamur maupun bahan kimia ringan."
        ],
        "kekurangan": [
            "Sirkulasi udara dan daya serap keringat rendah sehingga mudah terasa gerah.",
            "Mudah menyimpan bau keringat jika tidak segera dicuci."
        ],
        "contoh_pakaian": "Jersey olahraga, jaket windbreaker, pakaian aktif (activewear), jas hujan tipis, dan seragam kerja.",
        "perawatan": "Cuci dengan air dingin atau hangat suhu rendah, tidak perlu pemutih, keringkan dengan diangin-anginkan, dan setrika pada suhu rendah saja agar serat tidak meleleh."
    },
    "viscose": {
        "nama": "Viskosa / Rayon (Viscose)",
        "asal_serat": "Serat semi-sintetis yang berasal dari selulosa bubur kayu (seperti pohon eukaliptus atau bambu) yang diolah secara kimia lalu dipintal menjadi benang halus.",
        "ciri_tekstur": "Sangat lembut, halus, ringan, memiliki efek jatuh (drape) yang luwes, sedikit berkilau seperti sutra, dan terasa sejuk di kulit.",
        "kelebihan": [
            "Nyaman, adem, dan menyerap keringat dengan baik.",
            "Tampilan jatuh kain sangat elegan serta menyerap warna pewarnaan dengan tajam.",
            "Alternatif terjangkau untuk mendapatkan kesan lembut mirip sutra."
        ],
        "kekurangan": [
            "Serat melemah saat basah sehingga rentan melar atau sobek bila diperas keras.",
            "Cukup mudah kusut dan bisa menyusut jika terkena panas berlebih."
        ],
        "contoh_pakaian": "Blus wanita, gaun santai, kemeja pantai/kasual, gamis, dan lapisan dalam (furing) pakaian.",
        "perawatan": "Cuci tangan atau mode lembut dengan air dingin, jangan diperas kencang, jemur digantung di tempat teduh, dan setrika suhu rendah dari sisi dalam."
    },
    "silk": {
        "nama": "Sutra (Silk)",
        "asal_serat": "Serat protein alami mewah yang dipintal dari kepompong ulat sutra (Bombyx mori). Filamennya panjang, halus, dan memiliki penampang segitiga yang memantulkan cahaya.",
        "ciri_tekstur": "Permukaan sangat halus, licin, ringan, berkilau lembut secara alami, terasa sejuk saat cuaca panas namun tetap nyaman saat sejuk.",
        "kelebihan": [
            "Tampilan mewah dengan kilau alami dan rasa sangat lembut di kulit.",
            "Ringan, bernapas dengan baik, serta hipoalergenik.",
            "Kuat untuk ukuran serat yang sangat tipis."
        ],
        "kekurangan": [
            "Perawatan rumit dan sensitif terhadap keringat, parfum, serta sinar matahari langsung.",
            "Harga relatif mahal dan mudah meninggalkan bekas air atau noda."
        ],
        "contoh_pakaian": "Gaun pesta, kemeja formal, dasi, selendang (scarf), dan pakaian tidur premium.",
        "perawatan": "Cuci tangan sangat lembut memakai air dingin dan sabun pH netral (atau dry clean), jangan diperas, jemur di tempat teduh, dan setrika suhu paling rendah dari bagian dalam."
    },
}

DEFAULT_INFO = {
    "nama": "Kain Tidak Terdaftar",
    "asal_serat": "Belum ada data asal serat untuk kelas ini.",
    "ciri_tekstur": "Belum ada data ciri tekstur untuk kelas ini.",
    "kelebihan": ["Data belum tersedia."],
    "kekurangan": ["Data belum tersedia."],
    "contoh_pakaian": "-",
    "perawatan": "-"
}

app = Flask(__name__)

# State bersama untuk kamera & pengaturan
state_lock = threading.Lock()
camera_lock = threading.Lock()
cap = None
stream_active = False

settings = {
    "filter_aktif": True,
    "roi_size": 220,
    "frozen": False,
}

riwayat = deque(maxlen=7)
frozen_frame_jpg = None

latest_status = {
    "camera_on": False,
    "detected": False,
    "frozen": False,
    "label": None,
    "confidence": 0.0,
    "alasan_tolak": "Kamera belum aktif",
    "top3": [],
    "glcm": [],
    "info": None,
    "timestamp": 0.0,
}


def rasio_kulit(roi_bgr):
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([60, 133, 77]), np.array([255, 173, 127]))
    return float(np.count_nonzero(mask)) / mask.size


def gambar_sudut_kotak(img, x1, y1, x2, y2, warna):
    p = 22
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 1)
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * p, cy), warna, 3)
        cv2.line(img, (cx, cy), (cx, cy + dy * p), warna, 3)


def gambar_label_kotak(img, x1, y1, x2, teks, warna):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(teks, font, 0.52, 2)
    lebar_pita = max(x2 - x1, tw + 16)
    x_akhir = min(img.shape[1] - 2, x1 + lebar_pita)
    y_atas = max(2, y1 - th - 14)
    cv2.rectangle(img, (x1, y_atas), (x_akhir, y1), warna, -1)
    cv2.putText(img, teks, (x1 + 8, y1 - 7), font, 0.52, (15, 23, 42), 2)


def buka_kamera():
    global cap
    with camera_lock:
        if cap is None or not cap.isOpened():
            # Gunakan CAP_DSHOW dengan resolusi bawaan kamera (stabil di thread Flask Windows)
            c = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not c.isOpened():
                c.release()
                c = cv2.VideoCapture(0)
            if c.isOpened():
                for _ in range(5):
                    c.read()
            cap = c
        return cap.isOpened()


def lepas_kamera():
    global cap, stream_active
    stream_active = False
    with camera_lock:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None
    with state_lock:
        latest_status["camera_on"] = False


atexit.register(lepas_kamera)


def evaluasi_roi(roi_bgr, pakai_filter=True):
    """Jalankan ekstraksi GLCM multi-skala (penuh + inti tengah) + prediksi KNN + filter non-kain."""
    roi_200 = cv2.resize(roi_bgr, (200, 200))
    roi_gray = cv2.cvtColor(roi_200, cv2.COLOR_BGR2GRAY)

    # Evaluasi pada ROI penuh dan potongan tengah (70%) lalu rata-ratakan probabilitas agar lebih teliti
    h_r, w_r = roi_gray.shape
    pad = int(h_r * 0.15)
    inti_gray = cv2.resize(roi_gray[pad:h_r - pad, pad:w_r - pad], (200, 200))

    fitur_penuh = ekstrak_glcm(roi_gray)
    fitur_inti = ekstrak_glcm(inti_gray)
    fs_penuh = scaler.transform([fitur_penuh])
    fs_inti = scaler.transform([fitur_inti])

    jarak_p, _ = model.kneighbors(fs_penuh)
    jarak_i, _ = model.kneighbors(fs_inti)
    jarak_rata = float(min(jarak_p.mean(), jarak_i.mean()))

    proba = (model.predict_proba(fs_penuh)[0] + model.predict_proba(fs_inti)[0]) / 2.0
    idx = int(np.argmax(proba))
    conf = float(proba[idx])
    label = str(model.classes_[idx])

    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [
        {
            "kelas": str(model.classes_[i]),
            "nama": INFO_KAIN.get(str(model.classes_[i]).lower(), DEFAULT_INFO)["nama"],
            "persen": round(float(proba[i]) * 100.0, 1),
        }
        for i in top3_idx
        if float(proba[i]) > 0
    ]
    glcm_ringkas = [
        {"nama": nama, "nilai": round(float(val), 3)}
        for nama, val in ringkasan_glcm_d1(fitur_penuh)
    ]

    alasan = None
    if pakai_filter:
        inti_bgr = roi_200[40:160, 40:160]
        if rasio_kulit(inti_bgr) > KULIT_MAKS:
            alasan = "Wajah atau kulit terdeteksi di dalam kotak bidik"
        elif float(np.std(roi_gray)) < STD_MIN:
            alasan = "Permukaan terlalu polos atau pencahayaan terlalu gelap"
        elif jarak_rata > JARAK_MAKS:
            alasan = "Tekstur di luar pola kain pada dataset"
        elif conf < MIN_CONF:
            alasan = "Tekstur belum pasti, dekatkan permukaan kain ke kamera"

    return {
        "label": label,
        "conf": conf,
        "alasan": alasan,
        "top3": top3,
        "glcm": glcm_ringkas,
    }


def generate_frames():
    global stream_active, frozen_frame_jpg
    if not buka_kamera():
        with state_lock:
            latest_status["camera_on"] = False
            latest_status["detected"] = False
            latest_status["alasan_tolak"] = "Kamera tidak terdeteksi atau sedang dipakai aplikasi lain"
        return

    stream_active = True
    riwayat.clear()

    try:
        while stream_active:
            with state_lock:
                is_frozen = settings["frozen"]
                pakai_filter = settings["filter_aktif"]
                roi_size = settings["roi_size"]

            if is_frozen and frozen_frame_jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frozen_frame_jpg + b"\r\n"
                )
                time.sleep(0.12)
                continue

            with camera_lock:
                if cap is None or not cap.isOpened():
                    break
                ret, frame = cap.read()

            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            ukuran = min(roi_size, h - 60, w - 60)
            x1 = (w - ukuran) // 2
            # Geser kotak lebih ke bawah (+15% tinggi frame) agar pas di area baju/dada saat duduk
            y1 = min(h - ukuran - 12, (h - ukuran) // 2 + int(h * 0.15))
            x2, y2 = x1 + ukuran, y1 + ukuran

            res = evaluasi_roi(frame[y1:y2, x1:x2], pakai_filter=pakai_filter)

            if res["alasan"] is not None:
                riwayat.append(("__bukan__", 0.0, res["alasan"]))
            else:
                riwayat.append((res["label"], res["conf"], None))

            hasil_stabil = Counter(r[0] for r in riwayat).most_common(1)[0][0]

            if hasil_stabil == "__bukan__":
                alasan_stabil = next(
                    (r[2] for r in reversed(riwayat) if r[0] == "__bukan__"),
                    "Bukan kain",
                )
                warna = (0, 145, 255)  # oranye BGR
                teks_kotak = "BUKAN KAIN"
                detected = False
                conf_stabil = 0.0
                info_obj = None
                label_final = None
            else:
                alasan_stabil = None
                warna = (248, 189, 56)  # cyan #38BDF8 dalam BGR
                info_obj = INFO_KAIN.get(hasil_stabil.lower(), DEFAULT_INFO)
                teks_kotak = info_obj["nama"].upper()
                detected = True
                conf_stabil = float(np.mean([r[1] for r in riwayat if r[0] == hasil_stabil]))
                label_final = hasil_stabil

            gambar_sudut_kotak(frame, x1, y1, x2, y2, warna)
            gambar_label_kotak(frame, x1, y1, x2, teks_kotak, warna)

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                continue
            jpg_bytes = buf.tobytes()
            frozen_frame_jpg = jpg_bytes

            with state_lock:
                latest_status.update(
                    {
                        "camera_on": True,
                        "detected": detected,
                        "frozen": False,
                        "label": label_final,
                        "confidence": round(conf_stabil * 100.0, 1),
                        "alasan_tolak": alasan_stabil,
                        "top3": res["top3"],
                        "glcm": res["glcm"],
                        "info": info_obj,
                        "timestamp": time.time(),
                    }
                )

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"
            )
    finally:
        lepas_kamera()


# ============================================================
# ROUTES FLASK
# ============================================================
@app.route("/")
def index():
    meta = {
        "n_classes": len(model.classes_),
        "k_neighbors": int(model.n_neighbors),
        "classes": [str(c) for c in model.classes_],
        "roi_size": settings["roi_size"],
        "filter_aktif": settings["filter_aktif"],
    }
    return render_template("index.html", meta=meta)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/status")
def api_status():
    with state_lock:
        data = dict(latest_status)
        data["frozen"] = settings["frozen"]
    return jsonify(data)


@app.route("/api/settings", methods=["POST"])
def api_settings():
    body = request.get_json(silent=True) or {}
    with state_lock:
        if "filter_aktif" in body:
            settings["filter_aktif"] = bool(body["filter_aktif"])
            riwayat.clear()
        if "roi_size" in body:
            val = int(body["roi_size"])
            settings["roi_size"] = max(140, min(360, val))
        if "frozen" in body:
            settings["frozen"] = bool(body["frozen"])
            latest_status["frozen"] = settings["frozen"]
        return jsonify({"ok": True, "settings": dict(settings)})


@app.route("/api/camera/stop", methods=["POST"])
def api_camera_stop():
    lepas_kamera()
    with state_lock:
        settings["frozen"] = False
        latest_status["frozen"] = False
        latest_status["camera_on"] = False
    return jsonify({"ok": True})


@app.route("/api/predict_upload", methods=["POST"])
def api_predict_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "Tidak ada file gambar yang diunggah."}), 400
    f = request.files["file"]
    raw = f.read()
    if not raw:
        return jsonify({"ok": False, "error": "File gambar kosong."}), 400

    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"ok": False, "error": "Format file tidak valid. Gunakan JPG atau PNG."}), 400

    # Analisis multi-patch pada resolusi asli agar serat kain tidak hilang saat foto diambil agak jauh
    h, w = img.shape[:2]
    sisi = min(h, w)
    patches = []

    # 1) Potongan tengah standar (cocok untuk foto close-up / dataset)
    y0, x0 = (h - sisi) // 2, (w - sisi) // 2
    patches.append(img[y0:y0 + sisi, x0:x0 + sisi])

    # 2) Jika foto beresolusi besar (misal foto HP), ambil beberapa patch 240x240 di area tengah-kiri-kanan
    #    supaya serat kain tetap tajam dan celah lantai polos tidak mendominasi
    if sisi >= 480:
        pw = min(240, sisi // 2)
        grid_pts = [
            (0.35, 0.35), (0.35, 0.65),
            (0.50, 0.35), (0.50, 0.50), (0.50, 0.65),
            (0.65, 0.35), (0.65, 0.65),
        ]
        kandidat_patch = []
        for ry, rx in grid_pts:
            py = max(0, min(h - pw, int(h * ry) - pw // 2))
            px = max(0, min(w - pw, int(w * rx) - pw // 2))
            p_bgr = img[py:py + pw, px:px + pw]
            p_gray = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2GRAY)
            # Lewati patch yang terlalu polos/terang seperti lantai keramik putih
            std_p = float(np.std(p_gray))
            if std_p >= 12.0:
                kandidat_patch.append((std_p, p_bgr))
        # Ambil hingga 4 patch dengan tekstur paling jelas
        kandidat_patch.sort(key=lambda t: t[0], reverse=True)
        for _, p_bgr in kandidat_patch[:4]:
            patches.append(p_bgr)

    proba_total = np.zeros(len(model.classes_), dtype=float)
    glcm_terakhir = None
    for p_bgr in patches:
        p_200 = cv2.resize(p_bgr, (200, 200))
        p_gray = cv2.cvtColor(p_200, cv2.COLOR_BGR2GRAY)
        fitur = ekstrak_glcm(p_gray)
        fs = scaler.transform([fitur])
        proba_total += model.predict_proba(fs)[0]
        if glcm_terakhir is None:
            glcm_terakhir = [
                {"nama": nama, "nilai": round(float(val), 3)}
                for nama, val in ringkasan_glcm_d1(fitur)
            ]

    proba_rata = proba_total / len(patches)
    idx = int(np.argmax(proba_rata))
    label = str(model.classes_[idx])
    conf_pct = round(float(proba_rata[idx]) * 100.0, 1)
    info_obj = INFO_KAIN.get(label.lower(), DEFAULT_INFO)

    top3_idx = np.argsort(proba_rata)[::-1][:3]
    top3 = [
        {
            "kelas": str(model.classes_[i]),
            "nama": INFO_KAIN.get(str(model.classes_[i]).lower(), DEFAULT_INFO)["nama"],
            "persen": round(float(proba_rata[i]) * 100.0, 1),
        }
        for i in top3_idx
        if float(proba_rata[i]) > 0
    ]

    catatan = None
    if conf_pct < 45.0:
        catatan = "Foto tampak diambil dari jarak jauh atau masih ada latar lantai. Untuk hasil paling akurat, foto permukaan serat kain dari jarak dekat (10-15 cm) tanpa latar lantai."

    return jsonify(
        {
            "ok": True,
            "detected": True,
            "label": label,
            "confidence": conf_pct,
            "alasan_tolak": None,
            "catatan": catatan,
            "top3": top3,
            "glcm": glcm_terakhir or [],
            "info": info_obj,
        }
    )


if __name__ == "__main__":
    print("Menjalankan Web Identifikasi Tekstur Kain di http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
