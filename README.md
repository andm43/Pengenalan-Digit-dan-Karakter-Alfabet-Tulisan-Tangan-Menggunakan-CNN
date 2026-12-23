# Pengenalan Digit dan Karakter Alfabet Tulisan Tangan Menggunakan CNN

Mengenali satu karakter tulisan tangan dari foto: angka 0-9 dan huruf a-z (36 kelas, huruf besar dan kecil digabung). Proyek ini melanjutkan [versi HOG + SVM](https://github.com/andm43/Pengenalan-Digit-dan-Karakter-Alfabet-Tulisan-Tangan-Menggunakan-Fitur-HOG-dan-Klasifikasi-SVM).

## Hasil

| Model | Foto sendiri (901, 5-fold) | Tulisan orang lain (2.350 gambar EMNIST) |
|---|---|---|
| HOG + SVM ([repo terpisah](https://github.com/andm43/Pengenalan-Digit-dan-Karakter-Alfabet-Tulisan-Tangan-Menggunakan-Fitur-HOG-dan-Klasifikasi-SVM)) | 86,3% | 80,6% |
| **CNN** | **90,8%** | **90,4%** |

Kedua model diuji dengan foto dan pembagian data yang sama. Akurasi CNN per fold 89,5% sampai 91,7%. Tebakan acak untuk 36 kelas sekitar 2,8%.

![Confusion matrix CNN](reports/confusion_matrix_cnn.png)

## Cara kerja

1. **Preprocessing** (`src/preprocess.py`): pencahayaan diratakan, garis buku dibuang tanpa memotong goresan yang menempel, karakter di tengah diambil, lalu disamakan ukurannya.
2. **Pretraining** (`pretrain.py`): CNN belajar dari sekitar 110 ribu gambar EMNIST Balanced.
3. **Fine-tuning** (`train_cnn.py`): latihan dilanjutkan dengan foto sendiri, dicampur EMNIST supaya tetap mengenal gaya tulisan lain.
4. **Evaluasi**: tiap foto ditebak oleh model yang belum pernah melihatnya. Augmentasi hanya dipakai pada data latih.

## Keterbatasan

- 0/o, 1/i/l, dan 9/g/q masih sering tertukar karena bentuknya hampir sama. Dari satu karakter saja, sebagian kasus ini tidak bisa dibedakan.
- Foto sendiri hanya sekitar 25 per kelas (angka 0 hanya 18).
- Tulisan orang lain diukur dengan EMNIST, sumber yang sama dengan sebagian data latih. Akurasi pada foto dari penulis baru bisa berbeda.
- Pengaturan preprocessing dipilih dengan melihat foto yang sama dengan data evaluasi, jadi angka foto sendiri bisa sedikit optimistis.

## Menjalankan

```
pip install -r requirements.txt
streamlit run app.py
```

Model sudah tersedia di `models/`. Untuk melatih ulang: `python train_cnn.py`

Tebak satu gambar: `python predict.py --img dataset/images/b/b2.png`

## Cara memakai aplikasi

1. Jalankan `streamlit run app.py`, lalu buka http://localhost:8501 kalau browser tidak terbuka sendiri.
2. Pilih menu **Upload Image** dan upload foto PNG atau JPG. Bisa beberapa foto sekaligus.
3. Lihat gambar **Preprocessing**: karakter harus putih utuh di latar hitam. Kalau rusak, foto ulang.
4. Baca **Prediction** (tebakan), **Confidence** (keyakinan), dan **Kemungkinan lain** (dua tebakan berikutnya).

Menu **Live Webcam** menebak karakter di dalam kotak hijau, dan **Statistics** menampilkan rekap tebakan. Hentikan aplikasi dengan Ctrl+C di terminal.

Tips foto: satu karakter per gambar, posisikan di tengah, pakai pulpen gelap di kertas terang, dan hindari bayangan. Aplikasi ini tidak membaca kata atau kalimat.

## Data

- `dataset/originals.csv`: daftar 901 foto unik.
- `dataset/emnist_subset.npz`: 500 gambar latih dan 50 gambar uji per kelas dari EMNIST Balanced.

Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). EMNIST: an extension of MNIST to handwritten letters. https://arxiv.org/abs/1702.05373
