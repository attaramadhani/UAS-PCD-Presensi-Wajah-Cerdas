# Sistem Presensi Wajah Cerdas Berbasis Pengolahan Citra Digital

Proyek Akhir Mata Kuliah **Pengolahan Citra Digital (Kelas B)** — Program Studi Sistem Informasi, Fakultas Teknik, Universitas Trunojoyo Madura (2026).

- **Dosen Pengampu:** Dr. Fitri Damayanti, S.Kom., M.Kom.
- **Tim Penyusun (Kelompok 5):**
  1. **Attala Alif Ramadhani Tri Hida** (`230441100144`) — Koordinator & Arsitek Sistem
  2. **M. Rafly Kurniawan** (`240441100086`) — Pengembang Modul PCD & Anti-Spoofing
  3. **Moh. Yoga Dwi Prasetyo** (`240441100133`) — Pengujian, Evaluasi & Dokumentasi

---

## Ringkasan Arsitektur Pipeline

Aplikasi web berbasis **Streamlit** yang berjalan sepenuhnya secara lokal pada **CPU standar (tanpa GPU/IoT/APK)** dengan 4 komponen utama Pengolahan Citra Digital:

1. **Adaptive Low-Light Enhancement (`modules/enhancement.py`)**
   - Pemeriksaan ambang luminansi pada kanal `L*` ruang warna CIELAB (`μL ≥ 105,0` dan `σL ≥ 38,0` → *bypass* otomatis agar citra terang tidak mengalami *over-enhancement*).
   - Jika kondisi cahaya redup, sistem menerapkan **Adaptive Gamma Correction** (`γ ∈ [0,55; 0,90]`) dan **CLAHE** (`clipLimit = 2,2`, `tileGridSize = 8×8`) selektif hanya pada kanal `L*` sehingga rona warna kulit alami (`a*`, `b*`) tetap terjaga.
2. **Deteksi Multi-Wajah & Ekstraksi Fitur (`modules/face_engine.py`)**
   - **YuNet ONNX** (`face_detection_yunet_2023mar.onnx`) mendeteksi kotak wajah + 5 titik *landmark* anatomis sekaligus meluruskan wajah menjadi `112×112` piksel (*affine alignment*).
   - **SFace ONNX** (`face_recognition_sface_2021dec.onnx`) mengekstrak *embedding* `128` dimensi ternormalisasi L2. Untuk presensi kelas nyata, wajah baru dinyatakan cocok bila **skor Cosine `≥ 0,45`** (*dapat diatur pada rentang `0,35–0,75` di Sidebar*) dan unggul minimal **selisih aman `Δ ≥ 0,07`** terhadap kandidat kedua agar wajah yang belum terdaftar atau terlalu mirip tidak salah dikenali (sedangkan evaluasi *benchmark* pasangan LFW tetap diukur pada ambang standar `θ = 0,363`).
3. **Pertahanan Anti-Spoofing Hybrid Pra-CLAHE (`modules/spoofing_lbp.py`)**
   - Dieksekusi **langsung pada citra mentah (*Raw*) sebelum CLAHE** agar pantulan spekular dan pola kisi piksel layar ponsel tidak terdistorsi.
   - Menggabungkan **Ensemble MiniFASNetV2 (`2,7×`) & MiniFASNetV1SE (`4,0×`) ONNX** (bobot `0,78`) bersama **SVM RBF** terkalibrasi probabilitas atas **105 fitur Dual-Scale** (Uniform LBP multi-ruang warna `Gray/YCrCb/HSV`, spektrum energi `2D-FFT`, dan statistik bezel/tepi `Sobel + Canny`, bobot `0,22`) serta aturan pengaman *veto* layar/kertas (`P_FAS < 0,25`).
4. **Webcam Live Otomatis & Manajemen Sesi (`modules/live_webcam.py`, `modules/database.py`, `app.py`)**
   - Komponen kustom WebRTC `getUserMedia` di browser dengan *canvas overlay* real-time dan pemrosesan `@st.fragment` non-blocking.
   - Konfirmasi **2 frame berturut-turut** dan pembatasan ketat **maksimal 1× presensi per individu per sesi** (`SUDAH ABSEN (1×)`).
   - Penyimpanan permanen ke **SQLite (`presensi.db`)**, arsip **CSV**, dan ekspor **Excel (`.xlsx`)**.

---

## Struktur Direktori Repository

> **Catatan Berkas di GitHub:** Repository ini hanya menyimpan file inti aplikasi, bobot model siap pakai (`~40,6 MB`), skrip pelatihan/eksperimen, dokumen laporan/presentasi, dan 2 citra demo. Berkas dataset latih/uji berukuran besar (`data/raw_lfw/` ~380 MB dan `data/spoof_dataset/` ~115 MB) serta database biometrik lokal (`artifacts/db/*.npz`, `presensi.db`, `students_master.csv`) sengaja dikecualikan melalui `.gitignore` agar clone dan eksekusi tetap ringan.

```text
.
├── app.py                                                     # Aplikasi web utama Streamlit (4 Tab Editorial Daylight)
├── DESIGN.md                                                  # Kontrak desain visual & standar kontras WCAG AA
├── jalankan_demo.bat                                          # Peluncur 1-klik Windows (dukung Python sistem & portabel otomatis)
├── requirements.txt                                           # Daftar dependensi Python umum
├── requirements-lock.txt                                      # Versi pustaka terkunci sesuai lingkungan uji (Python 3.15)
├── .streamlit/config.toml                                     # Konfigurasi tema antarmuka Streamlit
├── modules/
│   ├── enhancement.py                                         # CIELAB L*, Adaptive Gamma, & CLAHE
│   ├── face_engine.py                                         # YuNet 5-landmark & SFace 128-D ONNX
│   ├── spoofing_lbp.py                                        # 105 fitur Dual-Scale + MiniFASNet Hybrid
│   ├── live_webcam.py                                         # Komponen WebRTC Webcam Live browser
│   └── database.py                                            # Enrollment NPZ/CSV & arsip SQLite/Excel
├── scripts/
│   ├── 01_download_models.py                                  # Unduh model ONNX publik & dataset LFW
│   ├── 02_train_antispoofing.py                               # Ekstraksi fitur, training SVM, & eval Hybrid
│   └── 03_run_experiments.py                                  # Uji kuantitatif LFW & Low-Light CLAHE
├── artifacts/
│   ├── models/                                                # Model ONNX + hasil training SVM (.joblib)
│   ├── experiments/                                           # JSON, CSV, & grafik 300 DPI hasil evaluasi
│   └── db/                                                    # Konfigurasi label konteks (ui_labels.json)
├── data/
│   └── demo_kelas/                                            # Citra sampel (lena.jpg, solvay_1927.jpg)
└── docs/
    ├── Laporan_Final_Project_PCD_Kelompok5.pdf                # Laporan Proyek Akhir lengkap
    ├── Laporan_Final_Project_PCD_Kelompok5.docx               # Sumber dokumen Microsoft Word siap sunting
    ├── referensi_kelompok5.bib                                # Berkas referensi BibTeX (10 rujukan ilmiah)
    └── Presentasi_Final_Project_PCD_Kelompok5_BahasaSederhana.pptx  # Salindia presentasi kelas
```

---

## Tutorial Instalasi & Menjalankan Aplikasi

Bobot model ONNX (`YuNet`, `SFace`, `MiniFASNetV2`, `MiniFASNetV1SE`) dan model SVM terlatih (`anti_spoof_svm.joblib`, `scaler_lbp.joblib`) sudah tersedia langsung di `artifacts/models/`, sehingga aplikasi bisa langsung dipakai tanpa harus melakukan *training* ulang.

### Cara 1 — Windows 1-Klik dengan `jalankan_demo.bat` (Direkomendasikan)

1. Unduh atau *clone* repository ini ke komputer Anda:
   ```bash
   git clone https://github.com/attaramadhani/UAS-PCD-Presensi-Wajah-Cerdas.git
   cd UAS-PCD-Presensi-Wajah-Cerdas
   ```
2. Klik dua kali file **`jalankan_demo.bat`**. Skrip peluncur dirancang dengan 3 lapis deteksi otomatis:
   - **Mode Portabel Bawaan:** Jika folder `python_portable/` tersedia, aplikasi langsung berjalan **tanpa butuh internet dan tanpa instalasi Python sistem**.
   - **Mode Python Sistem:** Jika tidak ada folder portabel, skrip mencari `py -3` atau `python` di sistem yang sudah memiliki OpenCV, Streamlit, scikit-learn, joblib, dan openpyxl.
   - **Mode Penyiapan Otomatis Tanpa Hak Admin:** Jika Python atau pustaka belum tersedia di perangkat baru, skrip menawarkan opsi `[1]` untuk mengunduh Python `3.15.0` portabel (~300 MB lengkap dengan `requirements-lock.txt`) secara lokal ke `python_portable/` tanpa mengganggu instalasi sistem Windows.
3. Tunggu beberapa detik hingga browser terbuka otomatis di **`http://localhost:8501`**. *(Jangan tutup jendela terminal `cmd` selama aplikasi dipakai).*

### Cara 2 — Instalasi Manual (Linux / macOS / Python Virtual Environment)

1. Pastikan Python `3.10+` terpasang (pengujian laporan dilakukan pada **Python `3.15`** sesuai `requirements-lock.txt`), lalu pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
   *(Atau gunakan `pip install -r requirements-lock.txt` bila ingin menyamakan seluruh versi paket dengan lingkungan uji).*
2. Jalankan server Streamlit:
   ```bash
   python -m streamlit run app.py
   ```
3. Buka **`http://localhost:8501`** di browser modern (Chrome/Edge/Firefox). Alamat `localhost` diperlukan oleh browser agar izin kamera **Webcam Live (`getUserMedia`)** aktif.

---

## Panduan Langkah demi Langkah Menggunakan Aplikasi

### Persiapan di Panel Samping (*Sidebar*)
- Periksa indikator status model (**YuNet + SFace ONNX** & **Hybrid MiniFASNet + SVM**) pada bagian atas sidebar untuk memastikan semua model aktif.
- Pilih **Konteks & Label Kustom** (*Perkuliahan/Sekolah*, *Kantor/Pegawai*, *Rapat/Event*, *Umum*, atau *Ketik Sendiri*) agar istilah kolom seperti `NIM` / `NIP` dan `Mahasiswa` / `Pegawai` menyesuaikan skenario demo Anda.
- Biarkan nilai kalibrasi bawaan untuk penggunaan standar (**Ambang Cosine SFace = `0,45`**, **Deteksi YuNet = `0,60`**, dan **Ambang Anti-Spoofing = `0,45`**).

### Langkah 1 — Daftarkan Wajah Peserta (Tab **Peserta / Mahasiswa**)
1. Buka tab **Peserta / Mahasiswa**.
2. Isi **ID Unik** (mis. NIM/NIP) dan **Nama Lengkap**.
3. Unggah **1–3 foto wajah jelas menghadap kamera** (atau ambil langsung lewat fitur kamera) agar *embedding* SFace lebih akurat pada variasi sudut dan cahaya, lalu klik simpan.
4. Anda dapat melihat daftar seluruh peserta terdaftar maupun menghapus data peserta tertentu dari panel pengelolaan daftar.

### Langkah 2 — Jalankan Sesi Presensi (Tab **Presensi**)
1. Buka tab **Presensi**, tentukan **Nama Sesi** (contoh: `Pertemuan 14 - Kelas PCD B`) dan **Durasi Sesi** (`10`, `15`, `30`, `60` menit, atau `Tanpa Batas`), lalu klik **Buka Sesi Presensi**.
2. Pilih salah satu dari 3 sumber masukan citra:
   - **Webcam Live (Otomatis):** Izinkan akses kamera browser. Arahkan wajah ke kamera tanpa perlu menekan tombol foto apa pun; bingkai wajah digambar real-time pada *canvas* browser.
   - **Upload / Kamera HP:** Unggah foto tunggal atau foto grup kelas langsung dari kamera ponsel.
   - **Citra Sampel:** Uji cepat menggunakan citra demo bawaan (`lena.jpg` atau `solvay_1927.jpg`).
3. Pahami arti warna kotak deteksi:
   - **Biru Muda (`MEMVERIFIKASI 1/2`):** Wajah cocok pada frame pertama, menunggu konfirmasi frame ke-2 (~1 detik).
   - **Hijau (`HADIR`):** Wajah asli terkonfirmasi hadir dan ID peserta langsung dikunci (`1×/sesi`).
   - **Biru Tua (`SUDAH ABSEN (1×)`):** Peserta yang sudah tercatat hadir tidak akan tercatat ganda meskipun muncul kembali di depan kamera.
   - **Merah (`SPOOF DIBLOKIR`):** Sistem mendeteksi wajah berasal dari layar HP/monitor atau foto cetak dan mencatatnya ke audit *log* spoof.
   - **Abu-Abu (`TIDAK TERDAFTAR`):** Skor Cosine di bawah ambang `0,45` atau selisih antar-kandidat `< 0,07`.
4. Bila diperlukan, gunakan panel **Koreksi Manual** untuk mengubah status peserta (`Hadir (Manual)`, `Izin`, `Sakit`).
5. Klik **Tutup & Simpan Sesi** setelah presensi selesai untuk mengarsipkan sesi ke SQLite/CSV dan mengunduh rekap **Excel (`.xlsx`)** / **CSV**.

### Langkah 3 — Inspeksi Tahap PCD (Tab **Lab PCD**)
- Unggah atau pilih citra apa saja untuk melihat secara transparan hasil tiap tahap pengolahan citra: perbandingan **Citra Asli vs Enhanced**, **kurva distribusi luminansi `L*` CIELAB**, **overlay 5 titik landmark YuNet**, wajah **ter-align `112×112`**, **peta warna Uniform LBP**, **histogram 10-bin LBP**, serta rincian **probabilitas MiniFASNet vs SVM**.

### Langkah 4 — Tinjau Bukti Kuantitatif (Tab **Evaluasi**)
- Menampilkan langsung grafik 300 DPI dan ringkasan metrik terukur untuk eksperimen LFW, Adaptive Low-Light CLAHE, dan Confusion Matrix Anti-Spoofing Hybrid tanpa harus membuka skrip terpisah.

---

## Sumber Dataset & Model Pralatih Penelitian Sebelumnya

| Aset / Komponen | Ukuran & Komposisi | Tautan Sumber Resmi | Kegunaan dalam Proyek |
| :--- | :--- | :--- | :--- |
| **Dataset 1: Labeled Faces in the Wild (LFW)** | 13.233+ citra wajah (300 pasang uji identik/berbeda & 60 citra uji gelap) | [vis-www.cs.umass.edu/lfw](http://vis-www.cs.umass.edu/lfw/) *(otomatis via `scripts/01_download_models.py`)* | Benchmark verifikasi identitas SFace (`θ = 0,363`) & simulasi Low-Light (Gamma `1,0`–`4,5`). |
| **Dataset 2: Anti-Spoofing Smartphone (`secondlife-ai`)** | `523` citra *full-frame* (`287` *real* `phone_real_*` + `236` *spoof* [`189` layar HP + `47` cetak]) | Sumber asli: [Hugging Face `secondlife-ai/anti-spoofing`](https://huggingface.co/datasets/secondlife-ai/anti-spoofing)<br>Arsip siap pakai (114,5 MB): [Google Drive Kelompok 5 (`Dataset_AntiSpoofing_Kelompok5_523citra.zip`)](https://drive.google.com/drive/folders/1LStpvFjFrSdjM77nhHZA7yeyMyF4VC-d?usp=sharing) | Pelatihan & validasi SVM RBF (`105` fitur Dual-Scale) serta evaluasi Hybrid Anti-Spoofing (`80%` latih / `20%` uji = 105 citra). |
| **Citra Demo Kelas Bawaan** | `2` citra (`lena.jpg`, `solvay_1927.jpg`) | Tersedia langsung di [`data/demo_kelas/`](data/demo_kelas/) | Demo cepat Tab Presensi, Lab PCD, & uji deteksi 29 multi-wajah serentak. |
| **Model Pralatih 1 & 2: YuNet & SFace ONNX** | `0,22 MB` (`YuNet`) & `36,90 MB` (`SFace`) | [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (Wu et al., 2023; Zhong et al., 2021) | Deteksi multi-wajah + 5-landmark & ekstraksi *embedding* identitas 128-D. |
| **Model Pralatih 3 & 4: MiniFASNetV2 & MiniFASNetV1SE ONNX** | `1,66 MB` (`2,7×`) & `1,66 MB` (`4,0×`) | [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) & [mirror ONNX](https://github.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx) (Minivision Technology, 2020, Apache-2.0) | Tulang punggung anti-spoofing multi-skala (bobot fusi `0,78` + aturan veto `P_FAS < 0,25`). |

---

## Panduan Training Ulang Model & Reproduksi Evaluasi

Ikuti 3 langkah berikut apabila Anda ingin mengunduh ulang aset mentah dari nol, melatih ulang model Anti-Spoofing SVM, atau mereproduksi grafik evaluasi:

### Langkah 1 — Unduh Model Pralatih ONNX & Dataset LFW
```bash
python scripts/01_download_models.py
```
Skrip ini otomatis:
- Mengunduh 4 model ONNX ke `artifacts/models/` (`face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`, `2.7_80x80_MiniFASNetV2.onnx`, dan `4_0_0_80x80_MiniFASNetV1SE.onnx`).
- Mengunduh dan menyimpan *cache* korpus publik **Labeled Faces in the Wild (LFW)** ke `data/raw_lfw/`.

### Langkah 2 — Siapkan Dataset Anti-Spoofing & Latih Model Hybrid
1. Unduh arsip **`Dataset_AntiSpoofing_Kelompok5_523citra.zip`** dari [Google Drive Dataset Anti-Spoofing](https://drive.google.com/drive/folders/1LStpvFjFrSdjM77nhHZA7yeyMyF4VC-d?usp=sharing) (atau unduh langsung dari [Hugging Face `secondlife-ai/anti-spoofing`](https://huggingface.co/datasets/secondlife-ai/anti-spoofing)) lalu ekstrak isinya agar terstruktur sebagai berikut:
   - `data/spoof_dataset/real/` → **287 citra** wajah asli (`phone_real_*`).
   - `data/spoof_dataset/spoof/` → **236 citra** serangan layar HP & cetak (`phone_screen_*` dan `print_printed_*`).
2. Jalankan pelatihan & evaluasi:
   ```bash
   python scripts/02_train_antispoofing.py
   ```
   **Proses yang dijalankan skrip:**
   - Mendeteksi ROI wajah via YuNet (menggunakan *fallback* full-frame bila gagal) dan mengekstrak **105 fitur Dual-Scale** (`1,0×` wajah dalam + `2,4×` konteks bezel, 2D-FFT, Sobel/Canny).
   - Membagi dataset **80% latih (418 citra) / 20% uji (105 citra)** secara *stratified* (`random_state=42`).
   - Melatih `StandardScaler` + **`SVC(kernel="rbf", C=3.0, gamma="scale")`** dengan kalibrasi probabilitas **`CalibratedClassifierCV(cv=5)`**.
   - Menyimpan hasil latih ke `artifacts/models/anti_spoof_svm.joblib` & `artifacts/models/scaler_lbp.joblib`.
   - Mengevaluasi fusi Hybrid (`0,78` MiniFASNet ONNX + `0,22` SVM) pada 20% data uji serta menghasilkan `artifacts/experiments/cm_antispoofing.png` dan `antispoof_eval.json`.

### Langkah 3 — Jalankan Eksperimen Kuantitatif (LFW & Adaptive Low-Light)
```bash
python scripts/03_run_experiments.py
```
Skrip ini menjalankan:
- **Eksperimen 1 (Verifikasi Identitas LFW):** Menguji `300` pasangan (`150` identik, `150` berbeda) dari `96` individu pada ambang `θ = 0,363`, menghasilkan `grafik_lfw_cosine.png`.
- **Eksperimen 2 (Adaptive Low-Light CLAHE):** Menguji `60` citra LFW pada simulasi penggelapan Gamma `1,0`, `2,5`, `3,5`, dan `4,5` sebelum vs sesudah enhancement (serta foto tambahan di `data/wider_lowlight/` bila diisi), menghasilkan `hasil_uji_lowlight.csv` dan `grafik_clahe_vs_raw.png`.
- Menyimpan ringkasan seluruh metrik ke `artifacts/experiments/eval_summary.json` yang langsung dibaca oleh **Tab Evaluasi** di antarmuka Streamlit.

---

## Ringkasan Hasil Evaluasi Terukur

| Pengujian | Skenario / Sampel | Hasil Utama |
| :--- | :--- | :--- |
| **Deteksi & Verifikasi LFW (`YuNet–SFace`)** | 300 pasangan uji (96 individu, `θ = 0,363`) | Akurasi **99,33%**, Presisi **100,00%**, Recall **98,67%**, F1 **99,33%**, Latensi CPU **5,83 ms/wajah** |
| **Ketahanan Low-Light (`Adaptive CLAHE`)** | 60 citra LFW × 4 tingkat gelap | Kondisi gelap ekstrem Gamma 4,5 pulih dari **96,67% → 100,00% (+3,33%)** |
| **Anti-Spoofing Hybrid** | 523 citra *smartphone* (105 uji 20%) + uji layar HP nyata | Akurasi uji **86,67%**, Recall Real **91,38%**, F1 **88,33%**, ROC-AUC **0,9231**; serangan HP nyata diblokir (`P(Real) = 0,039–0,040`) |
| **Deteksi Multi-Wajah Serentak** | Foto grup klasik `solvay_1927.jpg` | **29/29 wajah** terdeteksi dalam 1 proses |

---

## Dokumen Laporan & Presentasi (`docs/`)
- [`docs/Laporan_Final_Project_PCD_Kelompok5.pdf`](docs/Laporan_Final_Project_PCD_Kelompok5.pdf) — Laporan Proyek Akhir resmi (Bab I–V lengkap, arsitektur pipeline, sumber dataset & model penelitian terdahulu, analisis hasil & kegagalan, kesimpulan & saran, persamaan LaTeX native Word, serta Daftar Pustaka APA).
- [`docs/Laporan_Final_Project_PCD_Kelompok5.docx`](docs/Laporan_Final_Project_PCD_Kelompok5.docx) — Sumber dokumen Microsoft Word siap sunting.
- [`docs/referensi_kelompok5.bib`](docs/referensi_kelompok5.bib) — Berkas referensi BibTeX (10 rujukan ilmiah).
- [`docs/Presentasi_Final_Project_PCD_Kelompok5_BahasaSederhana.pptx`](docs/Presentasi_Final_Project_PCD_Kelompok5_BahasaSederhana.pptx) — Salindia presentasi akhir di kelas.
