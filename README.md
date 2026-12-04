# YtViral Lab

Aplikasi Streamlit untuk mendemonstrasikan klasifikasi viralitas relatif pada penelitian video YouTube bergenre *brainrot* dan horor anak.

- **Video Uji** menyediakan 7.639 video dari 44 kanal uji. Pilih filter label **Semua**, **Viral**, atau **Tidak viral**. Cari judul atau kanal, tinjau 12 fitur metadata, lalu pilih **Lihat Prediksi** untuk membandingkan hasil dengan label penelitian.
- **Link YouTube** menerima URL video publik dari salah satu kanal penelitian. **Tinjau Metadata** mengambil data YouTube terbaru, menampilkan 12 fitur dan patokan historis kanal pada 19 Juni 2026, serta memberi tahu jika video sudah tercatat di dataset. Jika video termasuk data uji, **Buka di Video Uji** membuka rekaman eksperimennya. **Lihat Prediksi** menjalankan model dan mengukur status video terhadap patokan historis.
- **Kanal Penelitian** memuat 218 kanal dan jumlah video analisisnya. Daftar ditampilkan 10 kanal per halaman, dengan tautan ke setiap kanal.
- **Evaluasi** menyajikan sembilan skenario yang membandingkan XGBoost, Random Forest, dan Linear SVM. Pilih skenario dan model untuk melihat confusion matrix, kurva Precision–Recall, kurva ROC, dan hasil pengacakan blok atribut jika tersedia.
- **Metodologi** merangkum sepuluh tahap penelitian dan menjelaskan 12 fitur masukan model.

## Isi proyek

| Berkas | Kegunaan |
| --- | --- |
| app.py | Tampilan Streamlit, pemilih video, hasil, dan daftar kanal. |
| research_views.py | Halaman evaluasi dan metodologi. |
| styles.css | Tata letak dan gaya visual YtViral Lab. |
| demo_core.py | Pengolahan 12 fitur, YouTube Data API, inferensi, dan aturan label historis. |
| models/RandomForest__snapshot__original.joblib | Model Random Forest tanpa resampling, kalibrator, fitur, dan ambang hasil eksperimen penelitian. |
| data/test_videos.csv | Video pada bagian uji, fitur, label, dan hasil prediksi eksperimen. |
| data/channel_baselines.csv | Nama kanal, jumlah video sampel dan viral, serta rata-rata dan simpangan baku penayangan dan interaksi pada skala logaritma. |
| data/video_membership.csv | Indeks ID seluruh video awal dan penanda apakah video masuk data analisis. |
| data/test_results.csv | Hasil evaluasi yang diambil dari keluaran notebook. |
| data/evaluation_details.json | Titik kurva dan hasil pengacakan blok atribut dari keluaran eksperimen. |
| data/manifest.json | Identitas dataset, versi pustaka, jumlah data, serta ambang label dan prediksi. |
| prepare_data.py | Menyiapkan kembali berkas data web dari repositori lampiran dan rekap asli. |

Data runtime dibuat dari dataset penelitian yang disediakan. Ambang keputusan dikunci dari eksperimen semula. Aplikasi memeriksa ulang probabilitas pada contoh data uji saat pertama kali memuat model.

## Deploy gratis ke Streamlit Community Cloud

1. Unggah berkas proyek ini ke satu repositori GitHub. Sertakan folder data, model di folder models, dan konfigurasi tema di .streamlit/config.toml.
2. Di Streamlit Community Cloud, pilih **Create app**, lalu pilih repositori, branch, dan **app.py** sebagai berkas utama.
3. Di **Advanced settings**, pilih **Python 3.13**, sesuai versi utama eksperimen.
4. Buka kolom **Secrets** dan isi pengaturan berikut dengan key dari proyek Google Cloud yang sudah mengaktifkan **YouTube Data API v3**.

   ~~~toml
   YOUTUBE_API_KEY = "ISI_DENGAN_API_KEY_YOUTUBE"
   ~~~

5. Pilih **Deploy**. Coba filter **Viral** dan **Tidak viral** di **Video Uji**, lalu pilih **Contoh dari data uji** di **Link YouTube** untuk memeriksa kedua tahap dan catatan dataset.

Streamlit menyimpan key di pengaturan privat aplikasi. Simpan Secret.txt secara terpisah dari repositori. Mode Video Uji tetap dapat dipakai ketika YouTube API belum dikonfigurasi. Jika artefak model belum terbaca, mode ini menampilkan keluaran eksperimen tersimpan dengan keterangan sumbernya.

### Menjalankan untuk pemeriksaan di laptop

Gunakan Python 3.13 dari folder proyek.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Pengaturan key untuk pemeriksaan di laptop dapat disimpan di **.streamlit/secrets.toml** dengan format yang sama dengan kolom Secrets. Berkas itu dikecualikan oleh .gitignore.

## Membuat ulang data aplikasi

Perintah ini membaca dataset dan hasil dari repositori lampiran penelitian, lalu menghasilkan enam berkas di folder data.

~~~powershell
python prepare_data.py --source "C:\lokasi\lampiran-klasifikasi-viralitas-youtube"
~~~

Jika dataset dan test_results.csv disediakan dalam folder terpisah, gunakan tambahan **--export-folder "C:\lokasi\Web Demo"**. Skrip memeriksa bahwa hash dataset dan hasil evaluasi cocok dengan eksperimen.

## Cara membaca hasil

Prediksi model memakai metadata video dan kanal. Status historis membandingkan penayangan serta jumlah suka dan komentar saat diperiksa dengan patokan dari sampel video kanal pada 19 Juni 2026. Hasil untuk video terbaru bersifat eksploratif.

Di tab **Link YouTube**, **Umur saat diperiksa** menunjukkan selisih antara waktu publikasi dan waktu metadata diambil dari API. **Umur untuk model** menggunakan definisi eksperimen, yaitu selisih hari penuh ke acuan 1 Januari 2026 UTC dengan nilai minimum satu hari. Keduanya ditampilkan terpisah agar umur aktual dapat dibaca sambil mempertahankan perilaku model penelitian.

[Repositori lampiran penelitian](https://github.com/oekxr/lampiran-klasifikasi-viralitas-youtube) · [Panduan deploy Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
