# Perbandingan Multiple Linear Regression, Ridge Regression, dan Stepwise Regression dalam Memprediksi Kuat Tekan Beton Berdasarkan Komposisi Material dan Umur Beton

Aplikasi Streamlit untuk proyek Analisis Data Multivariat. Aplikasi
membandingkan regresi linear berganda (OLS), Ridge Regression, dan Stepwise
Regression dalam memprediksi kuat tekan beton berdasarkan komposisi material
dan umur beton.

## Menjalankan aplikasi di komputer

Gunakan Python 3.10 atau lebih baru:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Di Windows PowerShell, aktifkan environment dengan:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Isi aplikasi

- Ringkasan dataset, sebaran kuat tekan, dan rata-rata kuat tekan berdasarkan
  umur beton.
- Perbandingan R², RMSE, dan MAE pada data uji yang sama.
- Form interaktif untuk mencoba prediksi dari setiap model.
- Statistik deskriptif dan pratinjau data.

Model menggunakan pembagian data latih/uji 75:25 (`random_state=42`).
Standardisasi dan pemilihan prediktor Stepwise dilakukan hanya pada data latih.
Baris duplikat dihapus sebelum model dilatih.

## Dataset

Dataset yang digunakan adalah **Concrete Compressive Strength** dari
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
Salinan CSV untuk aplikasi tersedia di `concrete_data.csv`.

## Publikasi ke GitHub

1. Buat repository baru di GitHub.
2. Dari folder `ADM`, inisialisasi Git dan commit berkas proyek:

   ```bash
   git init
   git add app.py requirements.txt README.md .gitignore concrete_data.csv Copy_of_tes_uas_adm.ipynb
   git commit -m "Add concrete strength Streamlit app"
   git branch -M main
   git remote add origin https://github.com/istighfar-lab/perbandingan-regresi-ols-ridge-stepwise-kuat-tekan-beton.git
   git push -u origin main
   ```

3. Repository tujuan:
   `https://github.com/istighfar-lab/perbandingan-regresi-ols-ridge-stepwise-kuat-tekan-beton`

Dokumen panduan PDF/DOCX dan file lock lokal tidak disertakan dalam commit.

## Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io/) dan masuk dengan
   GitHub.
2. Pilih **Create app**, lalu pilih repository, branch `main`, dan file utama
   `app.py`.
3. Pilih **Deploy**. Streamlit Cloud akan memasang dependency dari
   `requirements.txt`.
4. Setelah deployment berhasil, salin URL aplikasi untuk dicantumkan pada
   laporan atau presentasi proyek.

Tidak ada secrets atau kredensial yang diperlukan oleh aplikasi ini.
