import os #folder
import cv2 #membaca gambar&video
import numpy as np #komputasi numerik.
import joblib #menyimpan model machine learning ke file

from skimage.feature import hog #mengambil fitur dari gambar.
from sklearn.model_selection import train_test_split 
from sklearn.svm import SVC #membedakan 2 kelas mata
from sklearn.metrics import classification_report, accuracy_score

DATASET_PATH = "train_test_split"  # folder berisi Open_Eyes dan Closed_Eyes
IMG_SIZE = (64, 64) #uk gmbr

X = [] #menyimpan fitur
y = [] #menyimpan label

classes = {
    "Closed_Eyes": 0,
    "Open_Eyes": 1
}

for class_name, label in classes.items(): #membaca pasangan key-value
    folder = os.path.join(DATASET_PATH, class_name)

    for file_name in os.listdir(folder): #membaca gambar
        img_path = os.path.join(folder, file_name) 
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) #baca gambar dalam mode grayscale

        if img is None: #gambar ga kebaca skip
            continue

        img = cv2.resize(img, IMG_SIZE)  #diubah ukurannya menjadi 6464

        features = hog(
            img,
            orientations=9, #arah tepi horinzontal...
            pixels_per_cell=(8, 8), 
            cells_per_block=(2, 2), #stabil terhadap perbedaan pencahayaan.
            block_norm='L2-Hys' #fitur lebih stabil dan tidak terlalu dipengaruhi intensitas cahaya.
        )

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Jumlah data:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y #test 20, acak test 42, balance test CA10/OA10
)

model = SVC(kernel='linear', probability=True) #Membuat model, Mencari garis pemisah dua kelompok data, linear → garis lurus, model prediksi
model.fit(X_train, y_train) #belajar pola perbedaan antara mata terbuka dan tertutup/melatih model

y_pred = model.predict(X_test) #menebak label untuk data test./uji model

print("Accuracy:", accuracy_score(y_test, y_pred)) #mencetak akurasi model
print(classification_report(y_test, y_pred, target_names=["Closed_Eyes", "Open_Eyes"])) #menentukan mata tertutup/terbuka

joblib.dump(model, "svm_drowsiness.pkl") #membuat file
print("Model disimpan sebagai svm_drowsiness.pkl"); #menyimpan model