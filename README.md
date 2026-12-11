# Bike Sharing Analytics Dashboard

Dashboard interaktif berbahasa Indonesia untuk dataset UCI Bike Sharing, dengan tema Modern Professional biru-putih.

## Fitur
- Overview: KPI, tren penggunaan, komposisi pengguna.
- Descriptive Analytics: pola jam, hari, bulan, musim, dan cuaca.
- Diagnostic Analytics: korelasi, scatter plot, box plot, perbandingan hari kerja.
- Predictive Analytics: Linear Regression, Decision Tree, Random Forest; evaluasi MAE, RMSE, R²; simulasi prediksi.

## Persyaratan
- Python 3.10 atau lebih baru
- VS Code (direkomendasikan)
- Koneksi internet saat pertama kali memuat dataset UCI, atau file `hour.csv` yang diunggah manual.

## Cara menjalankan di Windows
1. Ekstrak folder project.
2. Buka folder `Bike_Sharing_Dashboard` di VS Code.
3. Buka Terminal > New Terminal.
4. Buat virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\activate
   ```

5. Instal library:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Jalankan dashboard:

   ```powershell
   streamlit run app.py
   ```

7. Browser akan membuka alamat lokal Streamlit (biasanya http://localhost:8501).

## Dataset
Aplikasi mencoba mengunduh `hour.csv` secara otomatis dari UCI Machine Learning Repository.
Jika unduhan otomatis gagal:
1. Unduh Bike Sharing Dataset dari https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
2. Ekstrak ZIP.
3. Pada sidebar dashboard, unggah file `hour.csv`.

## Catatan metodologi
- Target prediksi adalah `cnt` (total penyewaan per jam).
- `casual` dan `registered` sengaja tidak digunakan sebagai fitur prediktor karena keduanya merupakan komponen pembentuk `cnt`; memasukkannya akan menyebabkan target leakage.
- Data dibagi secara kronologis: 80% observasi awal untuk pelatihan dan 20% observasi akhir untuk pengujian.
- Dataset UCI menyimpan temperatur, kelembapan, dan kecepatan angin dalam skala ternormalisasi (umumnya 0–1).
- Kode cuaca: 1 cerah/sebagian berawan; 2 kabut/berawan; 3 hujan ringan; 4 kondisi cuaca berat.
- Hasil prediksi adalah estimasi berdasarkan data historis dan bukan jaminan permintaan aktual.

## Struktur
```text
Bike_Sharing_Dashboard/
├── app.py
├── requirements.txt
├── README.md
├── data/
└── models/
```
