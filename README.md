# Demo Klasifikasi Viralitas Video YouTube

Aplikasi Streamlit untuk mendemonstrasikan klasifikasi viralitas relatif pada penelitian video YouTube bergenre *brainrot* dan horor anak.

- **Video Uji** menyediakan 7.639 video dari 44 kanal uji. Pilih judul atau nama kanal, lalu bandingkan prediksi dengan label penelitian.
- **Link YouTube** menerima URL video publik dari salah satu kanal penelitian. Metadata diambil saat tautan diperiksa. Model memberikan probabilitas dan kelas, dan aplikasi menampilkan status berdasarkan patokan historis kanal 19 Juni 2026.
- **Kanal Penelitian** memuat 218 kanal dan jumlah video analisisnya. Daftar ditampilkan 10 kanal per halaman, dengan tautan ke setiap kanal.
- **Hasil Eksperimen** menyajikan hasil sembilan skenario yang membandingkan XGBoost, Random Forest, dan Linear SVM.

## Isi proyek

| Berkas | Kegunaan |
| --- | --- |
| app.py | Tampilan Streamlit, pemilih video, hasil, dan daftar kanal. |
| demo_core.py | Pengolahan 12 fitur, YouTube Data API, inferensi, dan aturan label historis. |
| models/RandomForest__snapshot__original.joblib | Model Random Forest tanpa resampling, kalibrator, fitur, dan ambang hasil eksperimen penelitian. |
| data/test_videos.csv | Video pada bagian uji, fitur, label, dan hasil prediksi eksperimen. |
| data/channel_baselines.csv | Nama kanal, jumlah video, serta rata-rata dan simpangan baku pada skala logaritma. |
| data/test_results.csv | Hasil evaluasi yang diambil dari keluaran notebook. |
| data/manifest.json | Identitas dataset, versi pustaka, jumlah data, serta ambang label dan prediksi. |
| prepare_data.py | Menyiapkan kembali berkas data web dari repositori lampiran dan rekap asli. |

Data runtime dibuat dari dataset penelitian yang disediakan. Ambang keputusan dikunci dari eksperimen semula. Aplikasi memeriksa ulang probabilitas pada contoh data uji saat pertama kali memuat model.

## Deploy gratis ke Streamlit Community Cloud

1. Unggah berkas proyek ini ke satu repositori GitHub. Sertakan berkas model di folder models dan empat berkas ringkas di folder data.
2. Di Streamlit Community Cloud, pilih **Create app**, lalu pilih repositori, branch, dan **app.py** sebagai berkas utama.
3. Di **Advanced settings**, pilih **Python 3.13**, sesuai versi utama eksperimen.
4. Buka kolom **Secrets** dan isi pengaturan berikut dengan key dari proyek Google Cloud yang sudah mengaktifkan **YouTube Data API v3**.

   ~~~toml
   YOUTUBE_API_KEY = "ISI_DENGAN_API_KEY_YOUTUBE"
   ~~~

5. Pilih **Deploy**. Uji satu video dari **Video Uji**, satu video dari **Link YouTube**, dan tombol **Berikutnya** pada daftar kanal setelah tautan aplikasi aktif.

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

Perintah ini membaca dataset dan hasil dari repositori lampiran penelitian, lalu menghasilkan empat berkas ringkas di folder data.

~~~powershell
python prepare_data.py --source "C:\lokasi\lampiran-klasifikasi-viralitas-youtube"
~~~

Jika dataset dan test_results.csv disediakan dalam folder terpisah, gunakan tambahan **--export-folder "C:\lokasi\Web Demo"**. Skrip memeriksa bahwa hash dataset dan hasil evaluasi cocok dengan eksperimen.

## Cara membaca hasil

Prediksi model memakai metadata video dan kanal. Status historis menggunakan penayangan serta jumlah suka dan komentar yang terbaru, terhadap patokan dari sampel video kanal pada 19 Juni 2026. Hasil untuk video terbaru bersifat eksploratif. Fitur umur tetap memakai acuan 1 Januari 2026, sehingga video yang terbit pada atau setelah tanggal tersebut mendapat nilai minimum satu hari.

[Repositori lampiran penelitian](https://github.com/oekxr/lampiran-klasifikasi-viralitas-youtube) · [Panduan deploy Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
