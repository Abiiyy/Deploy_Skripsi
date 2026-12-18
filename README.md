# Estimasi Stock Days: konvensional vs peramalan demand

Prototipe deployment skripsi *Perbandingan Metode Konvensional dan Metode Peramalan Demand dalam Estimasi Stock Days
pada Perusahaan Retail Sepeda Motor*. Aplikasi web (Streamlit) yang menampilkan estimasi Stock Days per cabang × series
dari tiga metode (MTD Agustus, Baseline, SARIMA) pada titik informasi 31 Agustus 2026. Data dummy.

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis (Streamlit Community Cloud)
1. Buat repositori GitHub baru, lalu unggah seluruh isi folder ini (`app.py`, `requirements.txt`, `data/`, `.streamlit/`).
2. Buka https://share.streamlit.io, masuk dengan GitHub, pilih **Create app**.
3. Pilih repositori, branch `main`, dan *Main file path* `app.py`, lalu **Deploy**.
4. Salin tautan publik (`https://....streamlit.app`) untuk dicantumkan di laporan.

## Isi folder
- `app.py`: aplikasi.
- `data/combos.csv`: Stock Days per kombinasi cabang × series (325 kombinasi bersetok).
- `data/forecast_daily.csv`: ramalan harian 1–7 September 2026 (Baseline, SARIMA, ARIMA) dan penjualan aktual.
- `data/history_daily.csv.gz`: penjualan harian 120 hari terakhir.
- `data/meta.json`: ringkasan angka.
- `build_data.py`: skrip pembuat berkas `data/` dari dataset skripsi (tidak perlu dijalankan untuk memakai aplikasi).

## Catatan
- Aplikasi menampilkan hasil yang sudah dihitung, bukan menghitung ulang model saat dibuka.
- Tab "Hasil terhadap acuan" mengutip angka dari laporan skripsi (Bab IV).
- Prototipe penelitian untuk tujuan akademik, bukan rekomendasi operasional.
