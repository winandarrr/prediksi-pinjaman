# prediksi-pinjaman
Aplikasi Streamlit untuk memprediksi **jumlah pinjaman (LoanAmount, dalam ribuan)** pemohon pinjaman.
Tugas Praktikum 10 - Data Mining (Model Deployment).

## Dataset
Loan Prediction (`train_u6lujuX_CVtuZ9i.csv`), 592 baris dengan LoanAmount terisi.
Target regresi: `LoanAmount`. Input: `ApplicantIncome`, `CoapplicantIncome`, `Loan_Amount_Term`,
`Education`, `Married`, `Dependents`, `Self_Employed`, `Property_Area`.

## Model
- Pipeline scikit-learn: imputasi + `StandardScaler` (numerik), imputasi + `OneHotEncoder` (kategorikal), lalu **Random Forest**
- Evaluasi pada data uji (20%): MAE = 32.66, RMSE = 55.517, R2 = 0.1639
- Disimpan dengan `joblib` sebagai `model_loan_pipeline.pkl` (scikit-learn 1.9.1)

## Menjalankan secara lokal
```
pip install -r requirements.txt
streamlit run loan_app.py
```

## Struktur
- `loan_app.py` : kode aplikasi Streamlit
- `model_loan_pipeline.pkl` : pipeline hasil serialisasi
- `requirements.txt` : dependensi (versi sesuai saat pelatihan)

## Fitur aplikasi
Caching model, validasi input, penanganan error, informasi model, dan visualisasi hasil.

## Catatan
Hasil adalah estimasi berdasarkan pola data latih, bukan keputusan persetujuan pinjaman.
