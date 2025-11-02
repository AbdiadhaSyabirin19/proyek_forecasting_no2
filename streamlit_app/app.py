import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import timedelta

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Forecasting Kualitas Udara (NO2)",
    page_icon="🌬️",
    layout="wide"
)

# --- HARAP ISI BAGIAN INI DARI NOTEBOOK ANDA ---
# 1. Ambil dari sel [12] (Klasifikasi 4 Kategori)
#    Ganti nilai 0.000... di bawah ini dengan output "Thresholds" Anda
Q1_THRESHOLD = 0.000024  # <--- GANTI INI DARI OUTPUT NOTEBOOK ANDA
Q2_THRESHOLD = 0.000035  # <--- GANTI INI DARI OUTPUT NOTEBOOK ANDA
Q3_THRESHOLD = 0.000054  # <--- GANTI INI DARI OUTPUT NOTEBOOK ANDA

# 2. Ambil dari sel [13] (Prediksi Masa Depan)
#    Ganti array di bawah ini dengan output: "Fitur awal untuk prediksi:"
#    (Pesan error Anda bilang model mengharapkan 2 fitur, jadi saya ganti placeholder ini jadi 2 angka)
#    Contoh: np.array([0.123, 0.456])
LAST_KNOWN_FEATURES = np.array([0.59757851, 0.5978483]) # <--- GANTI INI DENGAN 2 ANGKA DARI OUTPUT NOTEBOOK ANDA
# --------------------------------------------------


# --- Fungsi Helper ---

# Menggunakan cache agar model tidak di-load ulang setiap kali ada interaksi
@st.cache_resource
def load_model_and_scalers():
    """Memuat semua file .joblib yang diperlukan."""
    try:
        model = joblib.load("knn_model_optimal.joblib")
        f_scaler = joblib.load("feature_scaler.joblib")
        t_scaler = joblib.load("target_scaler.joblib")
        f_cols = joblib.load("feature_cols_list.joblib")
        return model, f_scaler, t_scaler, f_cols
    except FileNotFoundError as e:
        # Menampilkan error yang lebih spesifik
        st.error(f"Error File Tidak Ditemukan: {e.filename} tidak ada. Pastikan semua 4 file .joblib ada di folder 'streamlit_app'.")
        return None, None, None, None

def classify_air_quality(value, q1, q2, q3):
    """Memberi label kategori kualitas udara berdasarkan nilai."""
    if value <= q1:
        return "Sangat Rendah"
    elif value <= q2:
        return "Rendah"
    elif value <= q3:
        return "Sedang"
    else:
        return "Tinggi"

# --- Judul Aplikasi ---
st.title("🌬️ Dashboard Forecasting Kualitas Udara (NO2)")
st.markdown("Aplikasi ini memprediksi konsentrasi NO2 untuk beberapa hari ke depan menggunakan model Regresi K-Nearest Neighbors (kNN).")

# --- Memuat Model ---
model, f_scaler, t_scaler, f_cols = load_model_and_scalers()

if model:
    # --- Input dari Pengguna ---
    st.sidebar.header("Pengaturan Prediksi")
    days_to_forecast = st.sidebar.slider(
        "Pilih jumlah hari untuk diprediksi:",
        min_value=1,
        max_value=30,
        value=7,
        help="Geser untuk memilih berapa hari ke depan yang ingin Anda lihat prediksinya."
    )

    # Menambahkan tombol untuk menjalankan prediksi
    if st.sidebar.button("Buat Prediksi", type="primary"):
        
        # --- [PERBAIKAN LOGIKA] ---
        # Periksa KECOCOKAN FITUR di sini
        if len(LAST_KNOWN_FEATURES) != len(f_cols):
            st.error(
                f"Error: Fitur tidak cocok! \n"
                f"Model dilatih dengan {len(f_cols)} fitur ({f_cols}). \n"
                f"Tapi 'LAST_KNOWN_FEATURES' di app.py memiliki {len(LAST_KNOWN_FEATURES)} fitur. \n\n"
                f"Harap salin array 'Fitur awal untuk prediksi:' yang benar dari notebook Anda ke `app.py`."
            )
        
        # --- [PERBAIKAN LOGIKA] ---
        # HANYA jalankan prediksi jika fitur sudah cocok
        else:
            with st.spinner(f"Membuat prediksi rekursif untuk {days_to_forecast} hari..."):
                
                # --- Logika Prediksi Rekursif ---
                future_predictions_scaled = []
                current_features_np = LAST_KNOWN_FEATURES.copy()

                for _ in range(days_to_forecast):
                    # 1. Prediksi 1 langkah (input harus 2D)
                    pred_scaled_next = model.predict(current_features_np.reshape(1, -1))
                    
                    # 2. Simpan hasil prediksi (scaled)
                    future_predictions_scaled.append(pred_scaled_next[0])
                    
                    # 3. Update fitur (geser data dan masukkan prediksi baru)
                    current_features_np = np.roll(current_features_np, 1)
                    current_features_np[0] = pred_scaled_next[0]

                # 4. Denormalisasi semua hasil prediksi
                future_predictions_orig = t_scaler.inverse_transform(
                    np.array(future_predictions_scaled).reshape(-1, 1)
                )

                # 5. Buat DataFrame forecast
                today = pd.to_datetime("today").date() 
                future_dates = pd.date_range(
                    start=today + timedelta(days=1), 
                    periods=days_to_forecast
                )

                df_forecast = pd.DataFrame({
                    'Tanggal': future_dates,
                    'Prediksi_NO2': future_predictions_orig.flatten()
                })

                # 6. Klasifikasi hasil prediksi
                df_forecast['Kualitas Udara Prediksi'] = df_forecast['Prediksi_NO2'].apply(
                    classify_air_quality, args=(Q1_THRESHOLD, Q2_THRESHOLD, Q3_THRESHOLD)
                )
                
                # --- Menampilkan Hasil ---
                st.subheader(f"Hasil Prediksi {days_to_forecast} Hari ke Depan")
                st.dataframe(
                    df_forecast,
                    use_container_width=True,
                    column_config={
                        "Tanggal": st.column_config.DateColumn("Tanggal", format="DD-MM-YYYY"),
                        "Prediksi_NO2": st.column_config.NumberColumn("Nilai NO2 (mol/m²)", format="%.6f"),
                        "Kualitas Udara Prediksi": "Kategori"
                    }
                )

                # --- Menampilkan Grafik ---
                st.subheader("Grafik Tren Prediksi")
                chart_data = df_forecast.set_index('Tanggal')['Prediksi_NO2']
                st.line_chart(chart_data)

    # --- Menampilkan Legenda/Info ---
    st.sidebar.markdown("---")
    st.sidebar.header("Keterangan Kategori")
    st.sidebar.info(f"""
    Kategori kualitas udara didasarkan pada kuartil data historis:
    - **Sangat Rendah:** ≤ {Q1_THRESHOLD:.6f}
    - **Rendah:** ≤ {Q2_THRESHOLD:.6f}
    - **Sedang:** ≤ {Q3_THRESHOLD:.6f}
    - **Tinggi:** > {Q3_THRESHOLD:.6f}
    """)
else:
    st.error("Gagal memuat model. Aplikasi tidak dapat dijalankan.")