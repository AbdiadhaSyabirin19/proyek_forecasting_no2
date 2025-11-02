# 🌬️ Proyek Forecasting Kualitas Udara (NO2)

Proyek ini adalah pipeline *end-to-end* machine learning untuk melakukan forecasting (peramalan) konsentrasi polutan NO2.

Proses ini mencakup pengumpulan data, *preprocessing* (termasuk interpolasi, penanganan outlier, dan seleksi fitur autokorelasi), *hyperparameter tuning* model kNN, dan deployment sebagai aplikasi web interaktif.

## 🚀 Aplikasi Streamlit

Proyek ini di-deploy menggunakan Streamlit. Aplikasi ini memungkinkan pengguna untuk:
* Memilih jumlah hari ke depan yang ingin diprediksi.
* Melihat hasil prediksi nilai $NO_2$ (dalam $mol/m^2$).
* Melihat klasifikasi kualitas udara ("Sangat Rendah", "Rendah", "Sedang", "Tinggi") berdasarkan prediksi tersebut.

### Cara Menjalankan Aplikasi Streamlit (Lokal)

1.  Clone repositori ini.
2.  Buka terminal dan `cd` ke folder `streamlit_app`:
    ```bash
    cd proyek_forecasting_no2/streamlit_app
    ```
3.  Install library yang dibutuhkan:
    ```bash
    pip install -r requirements.txt
    ```
4.  Jalankan aplikasi:
    ```bash
    streamlit run app.py
    ```

## 🔬 Notebook Analisis

Seluruh proses analisis data, *preprocessing*, training model, dan evaluasi (termasuk pencarian K-Optimal) dapat ditemukan di dalam folder `coba/`:

* **`coba/crawl.ipynb`**: Notebook Jupyter yang berisi seluruh pipeline analisis.
* **`coba/hasil_data_no2.csv`**: Data mentah yang digunakan untuk analisis.

## 🛠️ Alur Kerja Machine Learning

1.  **Preprocessing**:
    * Mengatasi *missing value* dengan interpolasi linear berbasis waktu.
    * Menangani *outlier* dengan metode *clipping* (Persentil 1% dan 99%).
2.  **Feature Engineering**:
    * Mengubah data *time-series* menjadi *supervised* dengan 10 *lag features*.
    * Melakukan **Seleksi Fitur** menggunakan autokorelasi (memilih lag dengan korelasi $> 0.7$).
3.  **Normalisasi**:
    * Standardisasi data (Fitur X dan Target y) menggunakan **Z-Score (StandardScaler)**.
4.  **Training & Tuning**:
    * Melatih model **KNeighborsRegressor**.
    * Melakukan *hyperparameter tuning* untuk menemukan **K-Optimal** (berdasarkan RMSE terendah).
5.  **Evaluasi**:
    * Mengevaluasi model menggunakan **MAE**, **MSE**, **RMSE**, dan **MAPE**.
6.  **Forecasting**:
    * Mengimplementasikan fungsi prediksi **rekursif** untuk meramalkan 7 hari ke depan.