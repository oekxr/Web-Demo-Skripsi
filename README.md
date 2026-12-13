# Demo Klasifikasi Viralitas Video YouTube

Aplikasi Streamlit untuk mendemonstrasikan klasifikasi viralitas relatif pada penelitian video YouTube bergenre *brainrot* dan horor anak.

- **Video Uji** menyediakan 7.639 video dari 44 kanal uji. Gunakan **Acak** untuk mengisi pilihan video atau saring hasil dengan label **Viral** dan **Tidak viral**. Ketik judul, kanal, atau ID pada kolom **Video dari dataset**, atau gulir untuk melihat semua hasil. Pilih **Lihat Prediksi** untuk membandingkan hasil dengan label penelitian. Buka **Lihat 12 fitur model** untuk memeriksa input. Menu **Contoh untuk sidang** langsung memperlihatkan hasil benar, positif keliru, dan negatif keliru.
- **Link YouTube** menerima URL video publik dari salah satu kanal penelitian. **Tinjau Metadata** mengambil data YouTube terbaru, menampilkan 12 fitur dan patokan historis kanal pada 19 Juni 2026, serta memberi tahu jika video sudah tercatat di dataset. Jika video termasuk data uji, **Buka di Video Uji** membuka rekaman eksperimennya. **Lihat Prediksi** menjalankan model dan mengukur status video terhadap patokan historis.
- **Kanal Penelitian** memuat 218 kanal dan jumlah video analisisnya. Daftar ditampilkan 10 kanal per halaman, dengan tautan ke setiap kanal.

## Isi proyek

| Berkas | Kegunaan |
| --- | --- |
| app.py | Entry point Streamlit, alur Video Uji dan Link YouTube, serta daftar kanal. |
| demo_data.py | Pembacaan dan validasi manifest, video uji, patokan kanal, dan metrik. |
| demo_panels.py | Tampilan metadata, hasil, dan ringkasan evaluasi model. |
| live_metadata.py | Cache dan pembatasan tinjauan YouTube API. |
| video_picker.py | Kolom gabungan untuk mencari dan memilih video uji. |
| styles.css | Tata letak dan gaya visual demo. |
| static/fonts/ | Font WOFF2 dan lisensi DM Sans, Plus Jakarta Sans, serta JetBrains Mono dari Google Fonts. |
| demo_core.py | Pengolahan 12 fitur, YouTube Data API, inferensi, dan aturan label historis. |
| models/RandomForest__snapshot__original.joblib | Model Random Forest tanpa resampling, kalibrator, fitur, dan ambang hasil eksperimen penelitian. |
| data/test_videos.csv | Video pada bagian uji, fitur, label, dan hasil prediksi eksperimen. |
| data/channel_baselines.csv | Nama kanal, jumlah video sampel dan viral, serta rata-rata dan simpangan baku penayangan dan interaksi pada skala logaritma. |
| data/video_membership.csv | Indeks ID seluruh video awal dan penanda apakah video masuk data analisis. |
| data/test_results.csv | Hasil evaluasi yang diambil dari keluaran notebook. |
| data/evaluation_details.json | Lampiran titik kurva dan pengacakan blok atribut, disimpan untuk reproduksi hasil penelitian. |
| data/manifest.json | Identitas dataset, versi pustaka, jumlah data, serta ambang label dan prediksi. |
| prepare_data.py | Menyiapkan kembali berkas data web dari repositori lampiran dan rekap asli. |

Data runtime dibuat dari dataset penelitian yang disediakan. Ambang keputusan dikunci dari eksperimen semula. Aplikasi memeriksa checksum artefak sebelum membacanya dengan Joblib, lalu mencocokkan probabilitas contoh data uji. Tes regresi mencocokkan seluruh 7.639 prediksi.

## Akses demo sidang

Jalankan demo dari laptop dan gunakan **Video Uji** untuk presentasi. Mode ini memakai data serta model yang disimpan di proyek dan berjalan tanpa API key. Untuk membagikan tautan kepada dosen, siapkan repositori privat dan aktifkan akses aplikasi privat, lalu undang email dosen sebagai viewer. Pada saat audit, repositori lama masih publik. Pastikan visibilitas lampiran penelitian juga sesuai dengan cakupan akses yang dimaksud. [Pengaturan berbagi Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

### Deploy privat ke Streamlit Community Cloud

1. Unggah berkas proyek ini ke satu repositori GitHub. Sertakan folder data, model di folder models, folder static/fonts, dan konfigurasi tema di .streamlit/config.toml.
2. Di Streamlit Community Cloud, pilih **Create app**, lalu pilih repositori, branch, dan **app.py** sebagai berkas utama.
3. Di **Advanced settings**, pilih **Python 3.12**, versi utama yang diuji untuk demo.
4. Buka kolom **Secrets** dan isi pengaturan berikut dengan key dari proyek Google Cloud yang sudah mengaktifkan **YouTube Data API v3**.

   ~~~toml
   YOUTUBE_API_KEY = "ISI_DENGAN_API_KEY_YOUTUBE"
   ~~~

5. Pilih **Deploy** dan periksa aplikasi berstatus privat sebelum mengundang dosen. Coba filter **Viral** dan **Tidak viral** di **Video Uji**, lalu pilih **Contoh dari data uji** di **Link YouTube** untuk memeriksa kedua tahap dan catatan dataset.

Streamlit menyimpan key di pengaturan privat aplikasi. Simpan Secret.txt secara terpisah dari repositori. Mode Video Uji tetap dapat dipakai ketika YouTube API belum dikonfigurasi. Jika artefak model belum terbaca, mode ini menampilkan keluaran eksperimen tersimpan dengan keterangan sumbernya.

### Menjalankan untuk pemeriksaan di laptop

Gunakan Python 3.12 dari folder proyek.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
~~~

Pengaturan key untuk pemeriksaan di laptop dapat disimpan di **.streamlit/secrets.toml** dengan format yang sama dengan kolom Secrets. Berkas itu dikecualikan oleh .gitignore.

### Menjalankan tes

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
~~~

Tes memeriksa prediksi dan metrik eksperimen, checksum model, cache, anggaran permintaan, serta alur Streamlit dengan respons API tiruan. Untuk verifikasi deployment dengan API asli, buka **Link YouTube**, pilih **Contoh dari data uji**, lalu pastikan tampilan menunjukkan waktu pengambilan metadata dan prediksi.

### Kuota YouTube

Tinjauan baru untuk satu video dari kanal penelitian memakai paling banyak dua panggilan API. Metadata disimpan di memori selama 60 detik. Pada satu proses aplikasi, tinjauan yang belum tersedia di cache dibatasi 20 per menit dan 3.000 per 24 jam berjalan. Anggaran proses dimulai ulang ketika aplikasi restart. Satu sesi dapat meninjau enam ID video berbeda per menit. Kuota proyek Google Cloud tetap berlaku. Gunakan API key yang dibatasi ke YouTube Data API v3.

Sebelum memperluas akses, konfirmasi izin penggunaan metadata YouTube, retensi snapshot, dan penghitungan metrik turunan. Jalur persetujuan analitik berlaku untuk penggunaan yang memenuhi syarat. [Kebijakan YouTube API](https://developers.google.com/youtube/terms/developer-policies) · [Kebijakan tambahan analitik](https://developers.google.com/youtube/terms/derived-metrics-policy)

## Membuat ulang data aplikasi

Perintah ini membaca dataset dan hasil dari repositori lampiran penelitian, lalu menghasilkan enam berkas di folder data.

~~~powershell
python prepare_data.py --source "C:\lokasi\lampiran-klasifikasi-viralitas-youtube"
~~~

Jika dataset dan test_results.csv disediakan dalam folder terpisah, gunakan tambahan **--export-folder "C:\lokasi\Web Demo"**. Skrip memeriksa hash dataset dan hasil evaluasi, lalu menyelesaikan seluruh ekspor sementara sebelum mengganti berkas keluaran. Untuk uji ekspor, gunakan opsi **--output** dan jalankan saat aplikasi berhenti. Buka ulang aplikasi setelah berkas diganti.

## Cara membaca hasil

Prediksi model memakai metadata video dan kanal. Status historis membandingkan penayangan serta jumlah suka dan komentar saat diperiksa dengan patokan dari sampel video kanal pada 19 Juni 2026. Hasil untuk video terbaru bersifat eksploratif.

Di tab **Link YouTube**, **Umur saat diperiksa** menunjukkan selisih antara waktu publikasi dan waktu metadata diambil dari API. **Umur untuk model** menggunakan definisi eksperimen, yaitu selisih hari penuh ke acuan 1 Januari 2026 UTC dengan nilai minimum satu hari. Keduanya ditampilkan terpisah. Semua video yang terbit sejak 1 Januari 2026 memakai umur model satu hari. Panel hasil menampilkan presisi, recall, Average Precision, serta prevalensi dari video uji 2020–2025. Buka rincian untuk melihat matriks perbandingan. Kinerja pada video terbaru belum diukur.

[Repositori lampiran penelitian](https://github.com/oekxr/lampiran-klasifikasi-viralitas-youtube) · [Panduan deploy Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
