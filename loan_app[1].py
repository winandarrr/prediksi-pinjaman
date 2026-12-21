import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Prediksi Jumlah Pinjaman",
    page_icon="🏦",
    layout="centered",
)

# Konstanta aplikasi
MODEL_PATH = "model_loan_pipeline.pkl"
FITUR = [
    "ApplicantIncome", "CoapplicantIncome", "Loan_Amount_Term",
    "Education", "Married", "Dependents", "Self_Employed", "Property_Area",
]
INFO = {'algoritma': 'Random Forest',
 'dataset': 'Loan Prediction (train_u6lujuX_CVtuZ9i.csv)',
 'n_data': 592,
 'mae': 32.66,
 'rmse': 55.517,
 'r2': 0.1639,
 'rentang': {'ApplicantIncome': (150.0, 81000.0),
             'CoapplicantIncome': (0.0, 41667.0),
             'Loan_Amount_Term': (12.0, 480.0)},
 'target_min': 9.0,
 'q1': 100.0,
 'q3': 168.0,
 'median': 128.0,
 'mean': 146.41,
 'perbandingan': {'Algoritma': ['Random Forest',
                                'Gradient Boosting',
                                'Ridge Regression',
                                'Linear Regression'],
                  'RMSE CV': [60.981, 65.52, 73.514, 73.575],
                  'R2 CV': [0.511, 0.436, 0.31, 0.309]}}


@st.cache_resource
def muat_model(path):
    """Memuat pipeline sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


def kategori_pinjaman(nilai):
    """Mengelompokkan prediksi berdasarkan kuartil jumlah pinjaman pada dataset."""
    if nilai <= INFO["q1"]:
        return "Kecil"
    elif nilai <= INFO["q3"]:
        return "Sedang"
    return "Besar"


# Memuat model dengan penanganan error
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Tampilan utama
st.title("🏦 Prediksi Jumlah Pinjaman")
st.write(
    "Masukkan data pemohon pinjaman untuk memperoleh estimasi "
    "jumlah pinjaman (LoanAmount, dalam ribuan)."
)

# Input pengguna (3 numerik + 5 kategorikal)
kiri, kanan = st.columns(2)
with kiri:
    income = st.number_input("Pendapatan Pemohon (per bulan)", 0, 100000, 5000, step=100, key="income")
    co_income = st.number_input("Pendapatan Pendamping (per bulan)", 0, 100000, 0, step=100, key="co_income")
    term = st.number_input("Jangka Waktu Pinjaman (bulan)", 12, 480, 360, step=12, key="term")
    dependents = st.selectbox("Jumlah Tanggungan", ["0", "1", "2", "3+"], key="dependents")
with kanan:
    education = st.radio("Pendidikan", ["Graduate", "Not Graduate"], key="education")
    married = st.radio("Status Menikah", ["Yes", "No"], horizontal=True, key="married")
    self_employed = st.radio("Wiraswasta", ["No", "Yes"], horizontal=True, key="self_employed")
    area = st.selectbox("Wilayah Properti", ["Urban", "Semiurban", "Rural"], key="area")

# Tombol prediksi
if st.button("Prediksi Jumlah Pinjaman", key="btn"):
    nilai = {
        "ApplicantIncome": float(income),
        "CoapplicantIncome": float(co_income),
        "Loan_Amount_Term": float(term),
        "Education": education,
        "Married": married,
        "Dependents": dependents,
        "Self_Employed": self_employed,
        "Property_Area": area,
    }

    # Validasi input
    if income == 0 and co_income == 0:
        st.error("Pendapatan pemohon dan pendamping sama-sama 0. Isi minimal satu pendapatan.")
    else:
        luar = [
            f for f, (bawah, atas) in INFO["rentang"].items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih. "
                "Prediksi kurang reliable."
            )

        # Inferensi
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, INFO["target_min"])  # pinjaman tidak boleh di bawah minimum data
            st.subheader("Hasil Prediksi")
            st.metric("Prediksi Jumlah Pinjaman (ribuan)", f"{hasil:,.1f}")
            st.success(f"Kategori pinjaman: {kategori_pinjaman(hasil)}")

            # Visualisasi
            grafik = pd.DataFrame(
                {"Jumlah Pinjaman": [hasil, INFO["median"], INFO["mean"]]},
                index=["Prediksi", "Median dataset", "Rata-rata dataset"],
            )
            st.bar_chart(grafik)

# Informasi model
with st.expander("Tentang model"):
    st.write(f"**Algoritma:** {INFO['algoritma']}")
    st.write(f"**Dataset:** {INFO['dataset']} ({INFO['n_data']} baris)")
    st.write(f"**Target:** LoanAmount | **Praproses:** imputasi, StandardScaler, OneHotEncoder")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{INFO['mae']:.2f}")
    c2.metric("RMSE", f"{INFO['rmse']:.2f}")
    c3.metric("R²", f"{INFO['r2']:.3f}")
    st.caption("Perbandingan algoritma (RMSE validasi silang pada data latih):")
    st.dataframe(pd.DataFrame(INFO["perbandingan"]), hide_index=True)

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan keputusan persetujuan pinjaman."
)
