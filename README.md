# Klasifikasi Jenis Mangga (KNN)

Aplikasi desktop untuk mengenali enam jenis mangga (Aafush, Dasheri, Jamadar, Kesar,
Rajapuri, Totapuri) dari kamera atau file gambar.

## Menjalankan

```
python -m pip install -r requirements.txt
python app.py
```

## Pemakaian

1. Klik **Buka kamera**. Jika kamera yang terbuka salah, tutup lalu ganti **Nomor kamera**.
2. Letakkan satu mangga di dalam kotak, di atas kertas putih polos dengan cahaya merata.
3. Tekan **spasi** atau **Klasifikasi**. Centang **Langsung** untuk klasifikasi terus-menerus.
4. **Buka gambar** dipakai untuk menguji file foto.

Persentase adalah porsi suara tetangga terdekat, bukan peluang jawaban benar.
"Tidak dikenali" berarti objek jauh dari semua data latih.

### Menambah data latih

Setelah klasifikasi, pilih jenis yang benar lalu klik **Simpan sampel**. Sampel langsung
dipakai dan disimpan di `dataset/sampel_kamera.csv` beserta gambarnya di
`dataset/sampel_kamera/`. Ambil beberapa foto tiap jenis agar model menyesuaikan diri
dengan kamera dan pencahayaan Anda.

## Metode

1. Mangga dipisahkan dari latar berdasarkan beda warna, lalu di-crop.
2. Crop diskalakan ke sisi panjang 850 piksel, mendekati ukuran di dataset asli.
3. Sepuluh fitur dihitung: enam GLCM (rata-rata sudut 0, 45, 90, 135 derajat; jarak 5),
   eccentricity, hue, saturation, dan value.
4. Fitur distandardisasi, lalu KNN (Manhattan atau Euclidean) memilih kelas dengan
   voting berbobot jarak.

Fitur `metric` dari dataset lama tidak dipakai karena nilainya rusak (778 dari 780 sama).
Sebanyak 41 baris duplikat juga dibuang, sehingga tersisa 739 data.

Akurasi 5-fold cross-validation dengan K=5: Manhattan 77,5%, Euclidean 75,1%. Angka ini
berasal dari foto dataset, bukan dari kamera Anda.

## Struktur

- `app.py`: antarmuka
- `mangga/`: ekstraksi fitur, KNN, data, dan kamera
- `tests/`: jalankan dengan `python -m pytest tests` (perlu `pip install pytest`)
- `main.py`, `preprocessing.py`, `knn_*.py`, `test_*.py`: skrip lama, tidak dipakai aplikasi
