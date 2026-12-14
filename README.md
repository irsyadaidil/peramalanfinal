# Sistem Prediksi Harga Bawang Putih Menggunakan Algoritma Random Forest Regression

Aplikasi web berbasis **Python** dan **Streamlit** untuk penelitian **Prediksi Harga Bawang Putih Menggunakan Algoritma Random Forest Regression**.

## Fitur Utama

1. **Dashboard**: Ringkasan sistem, jumlah data, rentang periode dataset, metrik evaluasi model, dan grafik perkembangan harga bawang putih.
2. **Upload Dataset**: Mengunggah file Excel (`.xlsx`) atau CSV (`.csv`) berisi variabel `Tanggal`, `Harga Bawang Putih`, `Curah Hujan`, `Jumlah Hari Hujan`, dan `Inflasi` beserta validasi otomatis.
3. **Kelola Data (CRUD)**: Melihat/memfilter data (Read), menambah baris data baru (Create), mengubah data (Update), menghapus data (Delete), menyimpan perubahan ke file Excel, serta mereset ke dataset awal penelitian.
4. **Preprocessing**: Pengurutan kronologis berdasarkan tanggal, pembentukan fitur `X1` (harga bulan sebelumnya/lag-1), `X2` (curah hujan), `X3` (jumlah hari hujan), `X4` (inflasi), `X5` (nomor bulan), target `Y`, serta penghapusan baris lag yang tidak lengkap.
5. **Pembagian Data**: Pembagian kronologis **71 data training** (Februari 2016–Desember 2021) dan **24 data testing** (Januari 2022–Desember 2023).
6. **Pemodelan Random Forest**: Pelatihan `RandomForestRegressor` dengan parameter `n_estimators=100`, `max_depth=5`, `max_features=1.0`, `bootstrap=True`, `random_state=42`, `min_samples_split=2`, dan `min_samples_leaf=1`.
7. **Visualisasi Pohon**: Visualisasi struktur 3 pohon keputusan pertama (fitur pemisah, nilai batas/threshold, jumlah sampel, nilai prediksi node, dan jalur keputusan data uji).
8. **Evaluasi Model**: Tabel perbandingan harga aktual, prediksi Random Forest, dan Baseline Naive beserta perhitungan langsung **MAE**, **RMSE**, **MAPE**, **R²**, serta validasi silang terhadap file Excel penelitian.
9. **Feature Importance**: Grafik batang dan persentase kontribusi masing-masing fitur (`X1`–`X5`).
10. **Prediksi Tahun 2024**: Pelatihan ulang model pada seluruh data berlabel hingga Desember 2023 untuk proyeksi Januari–Desember 2024 secara rekursif dengan asumsi `X2`–`X4` menggunakan rata-rata historis bulan kalender yang sama (2016–2023).

## Struktur Proyek

```text
├── .streamlit/
│   └── config.toml
├── data/
│   ├── dataset_bawang_putih.xlsx
│   ├── dataset_penelitian_asli.xlsx
│   └── Hasil_Perhitungan_RF_Bawang_Putih_Revisi.xlsx
├── utils/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── modeling.py
│   ├── preprocessing.py
│   └── visualization.py
├── app.py
├── requirements.txt
└── README.md
```

## Cara Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Unggah seluruh file proyek ini ke repositori GitHub Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan hubungkan akun GitHub Anda.
3. Pilih repositori, branch (misalnya `main`), dan isi **Main file path** dengan `app.py`.
4. Klik **Deploy** — Streamlit Community Cloud akan memasang dependensi dari `requirements.txt` secara otomatis.
