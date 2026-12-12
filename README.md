# Perbandingan Decision Tree dan Random Forest untuk Klasifikasi Jenis Lensa Single Vision dan Bifokal Pasien BPJS di Optik Perkasa

Kode sumber pengolahan data skripsi:

- **Penulis:** Muhammad Al Hamdi (1305210051)
- **Program studi:** S1 Sains Data, Fakultas Informatika, Universitas Telkom
- **Tahun:** 2026

Repositori ini berisi seluruh kode yang digunakan untuk menghasilkan tabel dan gambar pada Bab 3 dan Bab 4 naskah skripsi.

## Isi repositori

| Berkas | Keterangan |
|---|---|
| `olah_data_skripsi.py` | Seluruh tahapan pengolahan data, pemodelan, evaluasi, dan pembuatan grafik |
| `hasil.json` | Ringkasan seluruh angka hasil percobaan yang dikutip dalam naskah |
| `pohon_kedalaman3.txt` | Aturan Decision Tree kedalaman 3 (Gambar 4.4) dalam bentuk teks |
| `fig/` | Grafik eksplorasi dan evaluasi (Gambar 3.2–3.5 dan 4.1–4.7, 300 dpi) |
| `requirements.txt` | Versi pustaka Python yang digunakan (sesuai Tabel 3.6) |

`hasil.json`, `pohon_kedalaman3.txt`, dan `fig/` adalah keluaran program saat dijalankan pada data penelitian. Isinya hanya angka ringkasan.

Data penjualan Optik Perkasa **tidak disertakan** karena berisi data pasien.

## Tahapan yang dijalankan

Urutan kode mengikuti subbab pada naskah:

| Subbab | Tahap |
|---|---|
| 3.2 | Pembacaan dataset (6.101 baris, 19 kolom) |
| 3.3 | Pelabelan dan seleksi kelas (lensa progresif dikeluarkan, Bifokal = 1) |
| 3.4 | Preprocessing: anonimisasi, nilai kosong, duplikat, konsistensi nilai refraksi, nilai ekstrem |
| 3.5 | Eksplorasi data: statistik deskriptif, distribusi kelas, usia, refraksi, korelasi (Gambar 3.2–3.5) |
| 3.6 | Pemilihan fitur (7 fitur) dan uji aturan "Add > 0" |
| 3.7 | Pembagian data 80:20 secara stratified, `random_state = 42` |
| 3.8–3.9 | Skenario 1 (hyperparameter bawaan), Skenario 2 (GridSearchCV, stratified 5-fold dengan shuffle, F1), Skenario 3 (kelompok fitur dan adisi) |
| 3.10 | Uji McNemar, aturan ambang usia, repeated stratified CV 10 × 5, MDI dan permutation importance, Decision Tree kedalaman 3 dan 4, analisis kesalahan per kelompok usia (Gambar 4.1–4.7) |

## Cara menjalankan

```bash
pip install -r requirements.txt

# dengan data penelitian
python olah_data_skripsi.py --data "Data_Penjualan_Gabungan_Jan-Jun_2026_BPJS.xlsx"

# uji coba dengan data sintetis (angka hasil tidak sama dengan naskah)
python olah_data_skripsi.py --demo
```

Opsi lain: `--sheet` untuk memilih sheet Excel dan `--out` untuk folder keluaran (bawaan `hasil`).

Proses lengkap memerlukan sekitar 3 menit pada komputer dua inti; sebagian besar waktunya untuk Grid Search Random Forest.

## Keluaran

| Berkas | Isi |
|---|---|
| `hasil/hasil.json` | Ringkasan seluruh angka hasil percobaan |
| `hasil/tabel_hasil.xlsx` | Seluruh tabel naskah, satu sheet per tabel |
| `hasil/pohon_kedalaman3.txt` | Aturan Decision Tree kedalaman 3 dalam bentuk teks |
| `hasil/fig/*.png` | Grafik eksplorasi dan evaluasi (300 dpi) |

## Reproduksibilitas

Seluruh proses acak memakai `random_state = 42`. Angka pada naskah diperoleh dengan versi pustaka di `requirements.txt`; versi scikit-learn yang berbeda dapat menghasilkan angka yang sedikit berbeda.
