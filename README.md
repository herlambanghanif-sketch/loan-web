# Prediksi Kelayakan Pinjaman (Loan Eligibility Prediction)

Aplikasi web sederhana untuk memprediksi kelayakan pinjaman menggunakan model Machine Learning berbasis **FastAPI** dan **scikit-learn**, yang telah di-deploy ke **Vercel**.

## Live Demo
- **Website:** https://loan-web-nip.vercel.app
- **Repository:** https://github.com/herlambanghanif-sketch/loan-web

## Fitur
- Input data pemohon pinjaman (Jenis Kelamin, Status Pernikahan, Jumlah Tanggungan, Pendapatan Bulanan, Jumlah Pinjaman, dan Riwayat Kredit).
- Prediksi status kelayakan pinjaman secara langsung: **DISETUJUI** atau **DITOLAK** beserta tingkat keyakinan (*confidence score*).

## Teknologi yang Digunakan
- **Backend:** FastAPI, Uvicorn
- **Machine Learning:** scikit-learn, pandas, joblib
- **Frontend:** HTML, CSS, JavaScript (`static/index.html`)
- **Deployment:** Vercel

## Struktur Proyek
```text
loan-web/
├── dataset/            # Dataset untuk pelatihan model
├── models/             # Model terlatih (joblib)
├── static/
│   └── index.html      # Tampilan antarmuka web
├── main.py             # Aplikasi utama FastAPI
├── train.py            # Skrip pelatihan model
├── requirements.txt    # Daftar dependensi Python
└── vercel.json         # Konfigurasi deployment Vercel
```

## Menjalankan Secara Lokal
1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan server FastAPI:
   ```bash
   uvicorn main:app --reload
   ```
3. Buka `http://127.0.0.1:8000` di browser.
