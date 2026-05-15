import cv2
import joblib
import numpy as np
import threading

from skimage.feature import hog
from playsound import playsound

MODEL_PATH = "svm_drowsiness.pkl"
ALARM_PATH = "alarm.mp3"

model = joblib.load(MODEL_PATH) #memuat model SVM yang sudah dilatih

face_cascade = cv2.CascadeClassifier( #load model deteksi objek
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier( #mendeteksi mata di dalam wajah
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

alarm_on = False #mencegah alarm diputar berulang-ulang
closed_counter = 0 #menghitung “berapa lama mata tertutup”
CLOSED_THRESHOLD = 35

def play_alarm():
    global alarm_on #variabel yang dibuat di luar fungsi dan bisa dipakai di seluruh program.
    if not alarm_on: #Mengecek apakah alarm sedang tidak aktif
        alarm_on = True
        try:
            playsound(ALARM_PATH)
        except Exception as e:
            print("Alarm error:", e)
        alarm_on = False

def extract_hog(img_gray): #mengambil fitur HOG dari gambar mata grayscale.
    img_gray = cv2.resize(img_gray, (64, 64))
    features = hog(
        img_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )
    return features.reshape(1, -1) #mengembalikan fitur HOG dalam bentuk yang siap dipakai model.

cap = cv2.VideoCapture(0) #Membuka webcam default

if not cap.isOpened():
    print("Webcam tidak bisa dibuka")
    exit() #Menghentikan program

while True:
    ret, frame = cap.read() #Ambil foto sekarang, berhasil atau tidak
    if not ret:
        print("Gagal membaca frame")
        break #keluar dari loop

    frame = cv2.flip(frame, 1) #membalik gambar flip horizontal (kiri-kanan) seperti cermin
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale( #mendeteksi wajah
        gray,
        scaleFactor=1.3,
        minNeighbors=5, #harus memeriksa gambar di berbagai ukuran.
        minSize=(80, 80) #wajah terdekat
    )

    status = "TIDAK ADA WAJAH" #cari wajah yang ukurannya cukup besar

    for (x, y, w, h) in faces: #looping semua wajah yang terdeteksi
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2) #menggambar kotak hijau(02552) di sekitar wajah
        cv2.putText(frame, "Wajah Terdeteksi", (x, y - 10), #menampilkan teks di layar, menampilkan teks di layar
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2) #jenis font, uk teks, hijau, ketebalan

        roi_gray = gray[y:y+h, x:x+w] #ambil bagian wajah saja, buang sisanya (crop)
        roi_color = frame[y:y+h, x:x+w] #ambil bagian wajah saja, buang sisanya

        eyes = eye_cascade.detectMultiScale( #mendeteksi mata di dalam area wajah
            roi_gray,
            scaleFactor=1.1, #mencari mata dengan ukuran yang lebih teliti
            minNeighbors=8, #mencaari 8 bukti kalo itu emang mata
            minSize=(25, 25) #mendeteksi mata di dalam area wajah
        )

        # Ambil maksimal 2 mata
        eyes = sorted(eyes, key=lambda e: e[0])[:2]  #urutkan semua mata berdasarkan posisi horizontal, aambil maksimal 2 mata

        eye_labels = [] #membuat list kosong untuk menyimpan hasil label setiap mata

        for (ex, ey, ew, eh) in eyes: #looping setiap mata yang terdeteksi
            # membuat koordinat crop yang aman
            pad = 5 #memberi tambahan ruang di sekitar area mata
            x1 = max(ex - pad, 0) #menentukan batas kiri crop mata
            y1 = max(ey - pad, 0) #menentukan batas kiri crop mata
            x2 = min(ex + ew + pad, roi_gray.shape[1]) #menentukan batas atas crop mata, ex + ew, Artinya posisi ujung kanan mata + pad, Tambah ruang 5 piksel lagi
            y2 = min(ey + eh + pad, roi_gray.shape[0]) #menentukan batas bawah crop mata

            eye_gray = roi_gray[y1:y2, x1:x2] #membuat koordinat crop yang aman

            cv2.rectangle(roi_color, (x1, y1), (x2, y2), (255, 0, 0), 2) #menggambar kotak di sekitar mata

            features = extract_hog(eye_gray) #menggambar kotak di sekitar mata
            pred = model.predict(features)[0]  #mengubah gambar mata menjadi fitur HOG,Ini tertutup
            prob = model.predict_proba(features)[0] #menebak apakah mata terbuka atau tertutup, Saya yakin 92% ini tertutup

            if pred == 0:
                label = "Tertutup"
                confidence = prob[0]
            else:
                label = "Terbuka"
                confidence = prob[1]

            eye_labels.append(label) #menambahkan label mata ke list eye_labels

            cv2.putText(
                roi_color,
                f"{label} ({confidence:.2f})",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,

                (0, 255, 255),
                1
            )

        # Logika status
        if len(eye_labels) >= 2: #mengecek apakah ada 2 atau lebih label mata, len fungsi menghitung jumlah item
            closed_count = eye_labels.count("Tertutup") #menghitung berapa banyak label "Tertutup" 
                status = "MENGANTUK"
                closed_counter += 1 #kalo mata terus tertutup maka akan status mengantuk
            else:
                status = "TERJAGA"
                closed_counter = 0 #menghitung berapa banyak label "Tertutup" di dalam eye_labels

        elif len(eye_labels) == 1: #menangani kasus kalau cuma satu mata yang terdeteksi
            if eye_labels[0] == "Tertutup": #mengecek apakah satu mata yang terdeteksi itu tertutup
                status = "MENGANTUK" 
                closed_counter += 1 
            else:
                status = "TERJAGA"
                closed_counter = 0 #reset status
        else:
            status = "MATA TIDAK TERDETEKSI"
            closed_counter += 1

        break

    if closed_counter >= CLOSED_THRESHOLD: #cek mata tertutup berapa frame
        status = "BANGUN!"
        cv2.putText(frame, status, (20, 50), #menampilkan status di layar
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3) #font, ukuran teks, warna, ketebalan teks

        if not alarm_on: #mengecek apakah alarm sedang tidak menyala
            threading.Thread(target=play_alarm, daemon=True).start() #kamera alrm jalan bareng,tugas thread = jalankan play_alarm, tugas thread = jalankan play_alarm, mulai
    else:
        color = (0, 255, 0) #warna default
        if status == "MENGANTUK":
            color = (0, 255, 255) #kalau status mengantuk, ubah warna jadi kuning
        elif status in ["BANGUN!", "MATA TIDAK TERDETEKSI"]:
            color = (0, 0, 255) #kalau status mengantuk, ubah warna jadi kuning

        cv2.putText(frame, status, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Deteksi Kantuk - SVM", frame) #tampilkan gambar di layar

    if cv2.waitKey(1) & 0xFF == ord("q"): #tekan q untuk keluar dari program
        break

cap.release() #Kalau user menekan tombol q, maka jalankan kode di bawahnya.
cv2.destroyAllWindows() #melepaskan webcam / menutup akses kamera