# Panduan Demo Skripsi — Klasifikasi Viralitas Video YouTube

## Penjelasan 30 detik untuk dosen

> Web ini mendemonstrasikan hasil penelitian saya tentang viralitas relatif pada video YouTube bergenre brainrot dan horor anak. Saya punya dua cara mencoba. **Video Uji** memakai rekaman dari eksperimen dan membandingkan prediksi dengan label penelitian. **Tautan YouTube** memakai metadata yang diambil dari YouTube dan membandingkan prediksi dengan kondisi video terhadap patokan lama kanalnya. Modelnya Random Forest. Setelah memilih video, saya bisa menunjukkan data yang masuk ke model, alasan label pembanding, dan contoh ketika model meleset.

## 1. Peta halaman

| Bagian | Fungsi |
| --- | --- |
| **Klasifikasi Viralitas Video YouTube** | Judul dan topik penelitian. Kata *klasifikasi* berarti menentukan salah satu dari dua kelas, yaitu **Viral** atau **Tidak viral**. |
| **Masukan Video** | Memilih sumber video dan melihat metadata sebelum menjalankan model. |
| **Video Uji** | Memakai 7.639 rekaman video dari 44 kanal pada bagian uji penelitian. Fitur dan label pembanding mengikuti rekaman eksperimen. |
| **Tautan YouTube** | Memakai tautan video publik dari salah satu kanal penelitian. Mode ini bisa menerima video baru yang belum ada di dataset. |
| **Hasil Klasifikasi** | Menampilkan skor model, keputusan model, label atau status pembanding, dan hasil perbandingannya. Sebelum prediksi dijalankan, panel menampilkan petunjuk. |
| **Daftar Kanal Penelitian** | Muncul di mode **Tautan YouTube**. Daftar ini membantu menemukan kanal yang bisa dipakai untuk mencoba mode tersebut. |

## 2. Cara memakai Video Uji

1. Pilih **Video Uji**.
2. Cari judul, nama kanal, atau ID di kolom **Pilih video uji**. Hasil bisa digulir. Angka di bawah kolom menunjukkan jumlah video yang cocok dengan pencarian dan filter.
3. Pilih satu hasil. Kamu juga bisa pakai tombol panah dan **Enter**. Tombol **×** menghapus isi pencarian.
4. Perhatikan identitas video. Buka **Lihat 12 fitur model** untuk melihat input model.
5. Klik **Lihat Prediksi**, lalu bandingkan **Prediksi model** dengan **Label Penelitian**.

| Kontrol | Artinya |
| --- | --- |
| **Acak** | Mengosongkan pencarian dan filter, lalu memilih satu video dari kumpulan data uji. |
| **Viral** | Menyaring berdasarkan **label penelitian**. Prediksi model untuk video di daftar ini masih bisa **Tidak viral**. |
| **Tidak viral** | Menyaring video yang label penelitiannya **Tidak viral**. Prediksi model masih bisa **Viral**. |
| **Rekaman penelitian · 19 Juni 2026** | Penanda sumber data. Mode ini memakai rekaman penelitian yang terkait dengan snapshot tersebut. Tanggal unggah ditampilkan terpisah pada identitas video. |
| **Dihitung dengan model penelitian** | Aplikasi berhasil memuat model dan menghitung skor untuk video yang dipilih. |
| **Hasil eksperimen tersimpan** | Jika model gagal dimuat, Video Uji masih bisa menampilkan skor dan prediksi yang disimpan saat eksperimen. Keterangan ini menunjukkan sumber hasilnya. |

Kalimat untuk dosen:

> Filter Viral mengambil video berdasarkan label yang sudah ada di dataset. Setelah itu model tetap membuat keputusan sendiri dari fitur videonya. Karena itu, filter Viral masih bisa menghasilkan prediksi Tidak viral.

## 3. Cara memakai Tautan YouTube

1. Pilih **Tautan YouTube**. Tempel tautan video publik dari kanal penelitian. Format umum seperti `youtube.com/watch?v=...`, Shorts, dan `youtu.be/...` bisa dipakai.
2. Klik **Tinjau Metadata**. Aplikasi mengambil data video dan kanal melalui YouTube Data API. Tombol **Contoh dari data uji** mengisi tautan contoh dan langsung menjalankan tahap tinjauan.
3. Baca **Usia saat diperiksa** dan buka **Lihat 12 fitur model** untuk melihat input serta waktu pengambilan. Waktu pengambilan tampil dalam WIB.
4. Klik **Lihat Prediksi**. Aplikasi memakai metadata yang sudah ditinjau. Panel menampilkan **Prediksi model** dan **Status terhadap Acuan Kanal** jika data untuk menghitungnya tersedia.

| Pesan atau kontrol | Artinya |
| --- | --- |
| **Video belum tercatat di dataset penelitian** | ID video belum ditemukan dalam indeks snapshot. Jika kanalnya terdaftar dan metadata tersedia, video tetap bisa diprediksi. |
| **Video tercatat di data awal, tetapi tidak masuk data analisis** | Video ada dalam indeks data awal, lalu tersisih saat pembersihan data penelitian. |
| **Video sudah tercatat pada bagian uji** | Video punya rekaman eksperimen. Tombol **Buka di Video Uji** membuka rekaman yang sama berdasarkan ID. |
| **Video sudah tercatat di dataset penelitian, di luar bagian uji** | Video ada dalam data analisis, tetapi bukan bagian dari 7.639 video uji yang dapat dipilih di demo. |
| **Video berasal dari kanal di luar daftar penelitian** | Kanal tersebut belum punya patokan penelitian di demo. Pilih salah satu dari 218 kanal yang tersedia. |
| **Metadata terkini tersedia setelah YouTube API diaktifkan** | Mode live membutuhkan API key. Tanpa key, aplikasi masih bisa mengecek keanggotaan video di indeks dataset dan membuka rekaman uji jika tersedia. |
| **Statistik kanal diisi nol** | Angka kanal yang tidak diberikan YouTube diisi nol mengikuti prosedur pengumpulan. Nol di sini bisa berarti data tidak tersedia. |
| **Prediksi atau status Tidak tersedia** | Prediksi live memerlukan model yang bisa dimuat. Status historis memerlukan penayangan, suka, dan komentar. Jika salah satu bagian tidak tersedia, baca keterangan panel untuk mengetahui bagian mana yang masih bisa ditampilkan. |

### Mengapa satu video bisa memberi hasil berbeda di kedua mode?

> ID videonya sama, tetapi datanya diambil pada waktu berbeda. Video Uji memakai fitur yang disimpan saat eksperimen. Tautan YouTube memakai nilai yang diberikan API saat diperiksa. Contohnya, jumlah pelanggan dan total penayangan kanal bisa berubah. Perbedaan input itu bisa mengubah skor model.

Untuk perbandingan di mode live, penayangan dan interaksi terkini juga bisa berubah. Patokan kanal tetap berasal dari snapshot penelitian.

### Apa bedanya dua umur ini?

- **Usia saat diperiksa** adalah waktu sejak video diunggah sampai metadata diambil dari API. Contohnya, video yang diunggah 10 hari sebelum diperiksa memiliki umur aktual sekitar 10 hari.
- **Usia video pada model** adalah jumlah hari penuh dari tanggal unggah ke **1 Januari 2026, 00.00 UTC**, dengan minimum satu hari. Jika video terbit pada atau sesudah acuan itu, angka yang masuk ke model tetap **1 hari**. Model masih bisa menghitung skor, tetapi hasil video terbaru bersifat eksploratif karena cara menghitung umur mengikuti eksperimen lama.

## 4. Arti setiap fitur yang masuk ke model

Metadata adalah keterangan yang melekat pada video dan kanal. Model memakai angka dan penanda dari metadata tersebut. Judul dan deskripsi muncul di demo sebagai panjang teks, sementara tag masuk sebagai jumlah dan penanda keberadaan.

| Kelompok | Fitur | Arti sederhana |
| --- | --- | --- |
| Video | **Durasi** | Panjang video dalam detik. |
| Video | **Panjang judul** | Jumlah karakter dalam judul. |
| Video | **Panjang deskripsi** | Jumlah karakter dalam deskripsi. |
| Video | **Jumlah tag** | Jumlah tag yang terisi pada metadata video. |
| Video | **Ada deskripsi** | Ya jika deskripsi berisi teks. Model menerima 1 untuk ya dan 0 untuk tidak. |
| Video | **Ada tag** | Ya jika metadata tag terisi. Model menerima 1 untuk ya dan 0 untuk tidak. |
| Waktu publikasi | **Usia video pada model** | Hari penuh menuju tanggal acuan eksperimen, dengan minimum satu hari. |
| Waktu publikasi | **Bulan unggah** | Bulan video dipublikasikan, seperti Januari atau Desember. |
| Waktu publikasi | **Hari unggah** | Hari dalam minggu saat video dipublikasikan, seperti Senin atau Minggu. |
| Kanal | **Pelanggan** | Jumlah pelanggan kanal pada sumber metadata yang dipakai. |
| Kanal | **Penayangan kanal** | Total penayangan kanal. Angka ini berbeda dari jumlah penayangan satu video. |
| Kanal | **Jumlah video kanal** | Total video yang dilaporkan pada metadata kanal. Angka ini berbeda dari jumlah video kanal yang masuk sampel penelitian. |

Nama video, nama kanal, tanggal lengkap, dan ID membantu mengenali video yang diperiksa. Model membaca 12 fitur di tabel. **Penayangan video, suka, dan komentar** digunakan untuk membuat pembanding viralitas. Ketiganya berbeda dari **total penayangan kanal**, yang masuk sebagai fitur model.

## 5. Cara membaca panel hasil

| Yang tampil | Cara menjelaskannya |
| --- | --- |
| **Random Forest** | Model yang menggabungkan keputusan banyak pohon. Setiap pohon memeriksa kombinasi fitur, misalnya panjang video atau jumlah pelanggan. Hasil gabungan menghasilkan skor kelas viral yang dikalibrasi pada eksperimen. |
| **Tanpa resampling** | Versi model yang ditampilkan memakai data latih dengan komposisi kelas aslinya. Video viral memang jauh lebih sedikit daripada video tidak viral. |
| **Probabilitas kelas viral** | Skor yang diberikan model untuk kelas viral pada satu video. Nilai **4,061%** adalah skor video tersebut. Angka performa model di banyak video ada di ringkasan evaluasi. |
| **Ambang keputusan** | Batas untuk mengubah skor menjadi kelas. Jika skor **sama dengan atau lebih dari 2,2795%** berdasarkan angka ambang eksperimen sebelum pembulatan, prediksinya **Viral**. Di bawah ambang, prediksinya **Tidak viral**. |
| **Batang dan tanda ambang** | Panjang batang menunjukkan skor di skala yang dipilih. Tanda tegak menunjukkan ambang. Ujung kanan bisa 10%, 20%, 50%, atau 100% agar skor rendah tetap terlihat. Skala visual bisa berubah, sedangkan ambang keputusannya tetap. |
| **Prediksi model** | Jawaban Random Forest setelah skor dibandingkan dengan ambang. |
| **Label Penelitian** | Hasil aturan pelabelan pada rekaman Video Uji. |
| **Status terhadap Acuan Kanal** | Di mode Tautan YouTube, hasil aturan ketika statistik video terkini dibandingkan dengan patokan historis kanalnya. |
| **Prediksi sesuai dengan label pembanding** | Model dan pembanding memberi kelas yang sama untuk video ini. |
| **Positif palsu** | Pada Video Uji, model menyebut Viral sementara label penelitian menyebut Tidak viral. Istilah lainnya *false positive*. |
| **Negatif palsu** | Pada Video Uji, model menyebut Tidak viral sementara label penelitian menyebut Viral. Istilah lainnya *false negative*. |

Kalimat untuk dosen:

> Angka 2,2795 persen adalah batas keputusan yang sudah ditetapkan eksperimen. Karena batasnya rendah, skor 4,061 persen sudah cukup untuk masuk kelas Viral pada demo ini. Itu hanya keputusan untuk satu video. Kemampuan model secara keseluruhan dilihat dari evaluasi data uji.

## 6. Mengapa penelitian memberi label Viral?

Di sini **viral berarti jauh di atas kebiasaan kanalnya sendiri**. Video dari kanal kecil dan besar bisa punya batas jumlah penayangan yang berbeda karena riwayat tiap kanal berbeda.

1. Hitung **interaksi** dengan menjumlahkan suka dan komentar.
2. Ubah penayangan dan interaksi ke skala **ln(1 + jumlah)**. Log membantu merapatkan jarak angka yang sangat besar. Tambahan 1 membuat jumlah nol tetap bisa dihitung.
3. Untuk masing-masing ukuran, hitung **z-score** dengan rumus `(nilai log video − rata-rata log kanal) ÷ simpangan baku log kanal`. Rata-rata diperoleh dengan menjumlahkan semua nilai lalu membaginya dengan jumlah video sampel, sedangkan simpangan baku menggambarkan seberapa menyebar nilai-nilai dalam sampel.
4. Video mendapat label **Viral** jika **z-score penayangan** dan **z-score interaksi** sama-sama **lebih dari 2,0**. Jika salah satu nilainya 2,0 atau lebih rendah, labelnya **Tidak viral**. Jika simpangan baku suatu ukuran nol, demo memakai z-score nol untuk ukuran itu.

Contoh sederhana. Jika z-score penayangan **2,30** dan interaksi **2,69**, keduanya melewati 2,0, sehingga labelnya **Viral**. Jika penayangannya **2,30** dan interaksi **1,90**, labelnya **Tidak viral**.

Di Video Uji, angka itu tampil di **Dasar Label Penelitian**. Di Tautan YouTube, angka yang bisa dihitung tampil di **Nilai terhadap Acuan Kanal**.

### Cara membaca Acuan Historis Kanal dan Daftar Kanal

- **Acuan Historis Kanal** menampilkan nama kanal, tanggal snapshot **19 Juni 2026**, jumlah video sampel, dan berapa video sampel yang mendapat label viral. Tabelnya memuat rata-rata dan simpangan baku dari **ln(1 + penayangan)** serta **ln(1 + suka + komentar)**. Angka di tabel sudah dalam skala log.
- **Daftar 218 Kanal Penelitian** menampilkan nomor urut, nama kanal, jumlah video yang masuk analisis untuk kanal itu, dan tombol **Buka Kanal**. **Sebelumnya** dan **Berikutnya** berpindah kelompok 10 kanal. **Kanal 11–20 dari 218 · Halaman 2 dari 22** berarti sedang melihat urutan kanal di halaman kedua.
- **Dua ambang yang sering tertukar**. Angka **2,0** adalah ambang z-score untuk membuat label pembanding. Angka **2,2795%** adalah ambang probabilitas untuk keputusan model.

## 7. Apa arti angka evaluasi di bawah hasil?

Evaluasi asli memakai **7.639 video**. Hanya **149 video** berlabel viral, atau **1,95%**. Artinya dalam 100 video uji, kira-kira dua video berlabel viral.

| Label penelitian | Model memprediksi Tidak viral | Model memprediksi Viral |
| --- | ---: | ---: |
| **Tidak viral** | 5.797 benar | 1.693 positif keliru |
| **Viral** | 105 negatif keliru | 44 benar |

| Metrik | Nilai | Arti sederhana |
| --- | ---: | --- |
| **Presisi** | **2,53%** | Dari 1.737 prediksi Viral, 44 sesuai dengan label penelitian. |
| **Recall** | **29,53%** | Dari 149 video berlabel Viral, model menemukan 44. |
| **Average Precision (AP)** | **0,0285** | Ringkasan hubungan antara presisi dan recall saat batas skor digeser. Angka ini memberi gambaran kemampuan model menempatkan video viral lebih tinggi menurut skornya. |
| **Prevalensi viral** | **1,95%** | Porsi video yang berlabel Viral di data uji. Ini menjelaskan mengapa perlu melihat presisi dan recall saat kelas viral sangat jarang. |

> Model bisa menemukan sebagian video viral, tetapi banyak prediksi Viral yang keliru. Karena itu, saya memakai web ini untuk menjelaskan perilaku dan batas kemampuan model penelitian.

## 8. Urutan demo saat presentasi

Mulai dengan **Video Uji** karena rekaman dan hasil eksperimennya tersedia tanpa YouTube API. Buka **Contoh klasifikasi** dan klik contoh yang ingin dibahas. Untuk video lain, pilih dari daftar dan klik **Lihat Prediksi**.

| ID video | Label penelitian | Prediksi model | Skor yang tampil | Yang bisa diterangkan |
| --- | --- | --- | ---: | --- |
| `GCQi1KaQxUY` | Viral | Viral | 4,061% | Skor melewati ambang dan kedua z-score penelitian melewati 2,0. |
| `Ra1-jNpYxIU` | Viral | Tidak viral | 2,058% | Kedua z-score melewati 2,0, tetapi skor model di bawah ambang. Ini negatif keliru. |
| `Ivufd7WnNUk` | Tidak viral | Viral | 2,324% | Skor model melewati ambang, tetapi aturan label penelitian tidak terpenuhi. Ini positif keliru. |

Setelah itu, buka **Tautan YouTube**, klik **Contoh dari data uji**, tunjukkan metadata dan patokan kanal, lalu jalankan prediksi. Jika API terkendala, lanjutkan penjelasan dengan tiga contoh di **Video Uji**. Ketiga skor di atas berasal dari rekaman eksperimen.

## 9. Yang terjadi di balik layar

- **Sumber data.** Dari 38.963 video awal, 38.929 masuk analisis di 218 kanal. Bagian uji berisi 7.639 video dari 44 kanal.
- **Model siap pakai.** Web memuat Random Forest yang sudah dilatih. Saat tombol prediksi ditekan, web memasukkan 12 fitur ke model dan membandingkan skornya dengan ambang eksperimen.
- **Pemeriksaan artefak.** Web mencocokkan sidik digital berkas model sebelum membukanya. Setelah itu, web membandingkan contoh hasil model dengan hasil eksperimen. Tes regresi juga mencocokkan seluruh prediksi data uji.
- **Pengambilan metadata.** Tinjauan baru dapat memakai dua panggilan API, satu untuk video dan satu untuk kanal. Metadata yang baru diambil bisa dipakai ulang selama 60 detik. Prediksi memakai hasil tinjauan yang sudah diperoleh. Batas tinjauan pada satu proses membantu menjaga kuota.
- **Pembagian tugas kode.** Streamlit menampilkan halaman. `app.py` mengatur alur, `demo_panels.py` merender metadata dan hasil, `demo_core.py` menghitung fitur dan prediksi, `video_picker.py` menangani pencarian, dan `live_metadata.py` menangani cache dan batas tinjauan.

## Sumber di proyek

- [Panduan teknis dan deployment](README.md)
- [Identitas dataset, tanggal acuan, dan ambang](data/manifest.json)
- [Rekaman dan prediksi video uji](data/test_videos.csv)
- [Metrik evaluasi eksperimen](data/test_results.csv)
- [Rumus fitur dan label historis](demo_core.py)
- [Tampilan panel hasil](demo_panels.py)
