"""
olah_data_skripsi.py
====================
Kode sumber pengolahan data skripsi:
  "Perbandingan Decision Tree dan Random Forest untuk Klasifikasi Jenis Lensa
   Single Vision dan Bifokal Pasien BPJS di Optik Perkasa"
  Muhammad Al Hamdi (1305210051) - S1 Sains Data, Fakultas Informatika,
  Universitas Telkom

Tahapan (mengikuti Bab 3 dan Bab 4 naskah):
  3.2  Pembacaan dataset
  3.3  Pelabelan dan seleksi kelas (progresif dikeluarkan, Bifokal = 1)
  3.4  Preprocessing (anonimisasi, nilai kosong, duplikat, konsistensi, ekstrem)
  3.5  Eksplorasi data (statistik deskriptif, distribusi kelas, usia, refraksi,
       korelasi) + Gambar 3.2-3.5
  3.6  Pemilihan fitur (7 fitur; uji aturan "Add > 0")
  3.7  Pembagian data 80:20 stratified, random_state = 42
  3.8  Model bawaan + GridSearchCV (stratified 5-fold, F1)
  3.9  Skenario 1, 2, 3
  3.10 Evaluasi, uji McNemar, aturan ambang usia, repeated CV 10x5,
       MDI + permutation importance, DT dangkal (kedalaman 3 dan 4),
       analisis kesalahan per kelompok usia + Gambar 4.1-4.7

Cara menjalankan:
  python olah_data_skripsi.py --data "Data Penjualan BPJS.xlsx"
  python olah_data_skripsi.py --data "Data Penjualan BPJS.xlsx" --sheet "Sheet1"
  python olah_data_skripsi.py --demo        (uji coba dengan data sintetis)

Keluaran (folder --out, bawaan "hasil"):
  hasil.json          ringkasan seluruh angka hasil percobaan
  tabel_hasil.xlsx    seluruh tabel (satu sheet per tabel naskah)
  pohon_kedalaman3.txt  aturan Decision Tree kedalaman 3 dalam bentuk teks
  fig/*.png           grafik eksplorasi dan evaluasi (300 dpi)

Pustaka: pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, openpyxl
"""

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 0. KONFIGURASI
# =============================================================================
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Nama kolom internal -> daftar kemungkinan nama kolom di berkas Excel.
# Pencocokan mengabaikan huruf besar/kecil, spasi, dan tanda baca, jadi
# "OD Sph", "OD SPH", dan "od_sph" dianggap sama. Jika nama kolom di Excel
# berbeda, cukup tambahkan namanya ke daftar di bawah ini.
ALIAS_KOLOM = {
    "no": ["No", "No."],
    "kode_pasien": ["Kode Pasien", "Kode"],
    "no_bpjs": ["No BPJS", "No. BPJS", "Nomor BPJS", "No Kartu"],
    "nama": ["Nama", "Nama Pasien"],
    "bulan": ["Bulan"],
    "tgl_faktur": ["Tgl Faktur", "Tanggal Faktur", "Tanggal"],
    "jenis_kelamin": ["Jenis Kelamin", "JK", "L/P"],
    "usia": ["Usia", "Umur"],
    "od_sph": ["OD Sph", "Sph OD", "R Sph"],
    "od_cyl": ["OD Cyl", "Cyl OD", "R Cyl"],
    "od_axis": ["OD Axis", "Axis OD", "OD Ax", "R Axis"],
    "os_sph": ["OS Sph", "Sph OS", "L Sph"],
    "os_cyl": ["OS Cyl", "Cyl OS", "L Cyl"],
    "os_axis": ["OS Axis", "Axis OS", "OS Ax", "L Axis"],
    "add": ["Add", "Adisi", "Addition", "ADD"],
    "pd": ["PD", "Pupil Distance"],
    "frame": ["Frame", "Bingkai"],
    "lensa": ["Lensa (Merk/Bahan)", "Lensa", "Merk Lensa"],
    "jenis_lensa": ["Jenis Lensa", "Tipe Lensa"],
}
KOLOM_WAJIB = ["usia", "od_sph", "od_cyl", "od_axis", "os_sph", "os_cyl",
               "os_axis", "jenis_lensa"]

FITUR_REFRAKSI = ["od_sph", "od_cyl", "od_axis", "os_sph", "os_cyl", "os_axis"]
FITUR_UTAMA = ["usia"] + FITUR_REFRAKSI                  # 7 fitur model utama
NAMA_TAMPIL = {"usia": "Usia", "od_sph": "OD Sph", "od_cyl": "OD Cyl",
               "od_axis": "OD Axis", "os_sph": "OS Sph", "os_cyl": "OS Cyl",
               "os_axis": "OS Axis", "add": "Add", "label": "Label (Bifokal)"}
NAMA_KELAS = ["Single Vision", "Bifokal"]

# Ruang pencarian hyperparameter (Tabel 3.5)
GRID_DT = {
    "criterion": ["gini", "entropy"],
    "max_depth": [None, 3, 5, 7, 10, 15],
    "min_samples_split": [2, 10, 20],
    "min_samples_leaf": [1, 5, 10, 20],
}                                                        # 144 kombinasi
GRID_RF = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}                                                        # 162 kombinasi

# Stratified 5-fold untuk GridSearchCV dengan shuffle=True dan random_state=42.
# Pengaturan ini yang menghasilkan Tabel 4.2-4.9 pada naskah; tanpa shuffle,
# hyperparameter terbaik dan seluruh hasil Skenario 2 berbeda.
CV_SHUFFLE = True

KELOMPOK_USIA = ["<18", "18–39", "40–59", "≥60"]


# =============================================================================
# UTILITAS
# =============================================================================
def judul(teks):
    print("\n" + "=" * 78 + f"\n{teks}\n" + "=" * 78)


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def ke_dioptri(seri):
    """Ubah nilai refraksi teks (mis. '-1,25', '+0.50', '−2', 'PL') menjadi float."""
    if pd.api.types.is_numeric_dtype(seri):
        return seri.astype(float)
    s = (seri.astype(str).str.strip()
         .str.replace("−", "-", regex=False)       # minus unicode
         .str.replace(",", ".", regex=False)
         .str.replace("+", "", regex=False)
         .str.replace("°", "", regex=False))
    s = s.replace({"PL": "0", "pl": "0", "Plano": "0", "plano": "0",
                   "-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(s, errors="coerce")


def kelompok_usia(usia):
    return pd.Series(np.select([usia < 18, usia < 40, usia < 60],
                               KELOMPOK_USIA[:3], KELOMPOK_USIA[3]),
                     index=usia.index)


def evaluasi(model, X_tr, y_tr, X_te, y_te):
    """Hitung metrik evaluasi pada data uji (kelas positif = Bifokal)."""
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return {
        "accuracy_latih": accuracy_score(y_tr, model.predict(X_tr)),
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "auc": roc_auc_score(y_te, proba),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        "_pred": pred,
        "_proba": proba,
    }


def ringkas(hasil):
    """Ambil metrik saja (tanpa array prediksi) untuk dicetak/disimpan."""
    return {k: v for k, v in hasil.items() if not k.startswith("_")}


def cetak_metrik(nama, h):
    tn, fp, fn, tp = np.array(h["confusion_matrix"]).ravel()
    print(f"{nama:<28} acc_latih={h['accuracy_latih']:.4f}  "
          f"acc={h['accuracy']:.4f}  prec={h['precision']:.4f}  "
          f"rec={h['recall']:.4f}  f1={h['f1']:.4f}  auc={h['auc']:.3f}  "
          f"[TN={tn} FP={fp} FN={fn} TP={tp}]")


def mcnemar(y, pred_a, pred_b):
    """Uji McNemar dengan koreksi kontinuitas (Edwards), df = 1.
    b = benar menurut A tetapi salah menurut B, c = kebalikannya."""
    benar_a, benar_b = (pred_a == y), (pred_b == y)
    b = int((benar_a & ~benar_b).sum())
    c = int((~benar_a & benar_b).sum())
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0}
    chi2 = max(0, abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "chi2": chi2, "p": float(stats.chi2.sf(chi2, 1))}


def _teks_param(v):
    """Tampilkan nilai hyperparameter: None/NaN -> 'None', 10.0 -> '10'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def simpan_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


# =============================================================================
# 3.2 PEMBACAAN DATA
# =============================================================================
def baca_data(path, sheet=0):
    judul("3.2 PEMBACAAN DATASET")
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=sheet, header=None)
        # Cari baris yang berisi nama kolom (mis. ada judul tabel di atasnya)
        baris_header = next(i for i in range(min(20, len(df)))
                            if any(_norm(v) == "jenislensa" for v in df.iloc[i]))
        df.columns = [str(c).strip() for c in df.iloc[baris_header]]
        df = df.iloc[baris_header + 1:].reset_index(drop=True)
        df = df.loc[:, [c != "nan" for c in df.columns]]
    df = df.dropna(how="all")                            # buang baris kosong total
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    print(f"Berkas : {path.name}")
    print(f"Ukuran : {df.shape[0]} baris x {df.shape[1]} kolom")

    # Samakan nama kolom ke nama internal
    peta = {}
    norm_ke_asli = {_norm(c): c for c in df.columns}
    for internal, aliases in ALIAS_KOLOM.items():
        for a in [internal] + aliases:
            if _norm(a) in norm_ke_asli:
                peta[norm_ke_asli[_norm(a)]] = internal
                break
    # Kasus adisi per mata (OD Add / OS Add) -> ambil nilai terbesar
    if "add" not in peta.values():
        add_mata = [norm_ke_asli[k] for k in ("odadd", "osadd", "addod", "addos")
                    if k in norm_ke_asli]
        if add_mata:
            df["add"] = df[add_mata].apply(ke_dioptri).max(axis=1)
            print(f"Kolom adisi per mata {add_mata} digabung (maksimum) -> 'add'")
    df = df.rename(columns=peta)

    hilang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if hilang:
        raise SystemExit(
            f"Kolom wajib tidak ditemukan: {hilang}\n"
            f"Kolom di berkas: {list(df.columns)}\n"
            "Tambahkan nama kolom yang sesuai ke ALIAS_KOLOM di bagian atas kode.")
    tak_dikenal = [c for c in df.columns if c not in ALIAS_KOLOM and c != "add"]
    if tak_dikenal:
        print(f"Kolom lain (tidak dipakai): {tak_dikenal}")

    for c in ["usia"] + FITUR_REFRAKSI + (["add"] if "add" in df.columns else []):
        df[c] = ke_dioptri(df[c])

    info = {"jumlah_baris_awal": len(df), "jumlah_kolom_awal": df.shape[1]}
    if "bulan" in df.columns:
        per_bulan = df["bulan"].value_counts(sort=False).to_dict()
        info["transaksi_per_bulan"] = {str(k): int(v) for k, v in per_bulan.items()}
        print("Transaksi per bulan:", info["transaksi_per_bulan"])
    if "jenis_kelamin" in df.columns:
        jk = df["jenis_kelamin"].value_counts()
        info["jenis_kelamin"] = {str(k): int(v) for k, v in jk.items()}
        print("Jenis kelamin:", {k: f"{v} ({v / len(df):.1%})" for k, v in jk.items()})
    return df, info


# =============================================================================
# 3.3 PELABELAN DAN SELEKSI KELAS
# =============================================================================
def pelabelan(df):
    judul("3.3 PELABELAN DAN SELEKSI KELAS")
    jl = df["jenis_lensa"].astype(str).str.lower().str.strip()
    kategori = np.select(
        [jl.str.contains("progres"),
         jl.str.contains("bifo|kryptok|krip|flat ?top|d ?top", regex=True),
         jl.str.contains("single|^sv$", regex=True)],
        ["Progresif", "Bifokal", "Single Vision"], default="TIDAK DIKENAL")
    df = df.assign(kategori_lensa=kategori)
    hitung = df["kategori_lensa"].value_counts()
    print("Kategori Jenis Lensa pada data awal:")
    for k, v in hitung.items():
        print(f"  {k:<15} {v:>6}")
    if "TIDAK DIKENAL" in hitung:
        contoh = df.loc[df["kategori_lensa"] == "TIDAK DIKENAL", "jenis_lensa"].unique()[:10]
        raise SystemExit(f"Ada nilai Jenis Lensa yang tidak dikenali: {contoh}\n"
                         "Sesuaikan pola pada fungsi pelabelan().")
    n_prog = int((df["kategori_lensa"] == "Progresif").sum())
    df = df[df["kategori_lensa"] != "Progresif"].copy()
    df["label"] = (df["kategori_lensa"] == "Bifokal").astype(int)  # Bifokal = 1
    print(f"Progresif dikeluarkan: {n_prog} baris -> tersisa {len(df)} baris")
    return df, {"kategori_awal": hitung.to_dict(), "progresif_dikeluarkan": n_prog,
                "baris_setelah_seleksi": len(df)}


# =============================================================================
# 3.4 PREPROCESSING
# =============================================================================
def preprocessing(df):
    judul("3.4 PREPROCESSING")
    lap = {}

    # a. Anonimisasi
    dibuang = [c for c in ["no_bpjs", "nama"] if c in df.columns]
    df = df.drop(columns=dibuang)
    print(f"a. Anonimisasi: kolom dihapus {dibuang}")

    # b. Nilai kosong
    kolom_cek = FITUR_UTAMA + ["label"]
    kosong = df[kolom_cek].isna().sum()
    print("b. Nilai kosong per kolom yang digunakan:")
    print(kosong.to_string())
    for mata in ("od", "os"):                 # aksis kosong pada silinder nol -> 0
        m = df[f"{mata}_axis"].isna() & (df[f"{mata}_cyl"] == 0)
        if m.any():
            df.loc[m, f"{mata}_axis"] = 0
            print(f"   {mata.upper()} Axis kosong pada silinder 0 diisi 0: {m.sum()} baris")
    n_sebelum = len(df)
    df = df.dropna(subset=kolom_cek)
    lap["baris_kosong_dihapus"] = n_sebelum - len(df)
    if lap["baris_kosong_dihapus"]:
        print(f"   PERINGATAN: {lap['baris_kosong_dihapus']} baris dengan nilai kosong dihapus")
    if "add" in df.columns:
        n_add_kosong = int(df["add"].isna().sum())
        df["add"] = df["add"].fillna(0)        # adisi kosong = tanpa adisi
        lap["add_kosong_diisi_0"] = n_add_kosong
        if n_add_kosong:
            print(f"   Add kosong diisi 0 (tanpa adisi): {n_add_kosong} baris")

    # c. Duplikat
    kolom_transaksi = [c for c in df.columns if c not in ("no", "kategori_lensa")]
    n_identik = int(df.duplicated(subset=kolom_transaksi).sum())
    df = df.drop_duplicates(subset=kolom_transaksi)
    n_kombinasi = int(df.duplicated(subset=FITUR_UTAMA + ["label"]).sum())
    n_kombinasi_semua = int(df.duplicated(subset=FITUR_UTAMA + ["label"], keep=False).sum())
    lap.update(duplikat_identik=n_identik, duplikat_kombinasi_resep=n_kombinasi,
               baris_terlibat_kombinasi_sama=n_kombinasi_semua)
    print(f"c. Duplikat identik pada seluruh atribut transaksi: {n_identik} (dihapus)")
    print(f"   Baris dengan kombinasi usia+refraksi+label yang sama dengan baris "
          f"lain: {n_kombinasi} (keep='first'), {n_kombinasi_semua} baris terlibat "
          "-> dipertahankan")

    # d. Konsistensi nilai refraksi
    kolom_dioptri = ["od_sph", "od_cyl", "os_sph", "os_cyl"] + \
                    (["add"] if "add" in df.columns else [])
    bukan_kelipatan = {c: int((~np.isclose(df[c] * 4, np.round(df[c] * 4))).sum())
                       for c in kolom_dioptri}
    cyl_positif = {c: int((df[c] > 0).sum()) for c in ("od_cyl", "os_cyl")}
    print(f"d. Nilai bukan kelipatan 0,25 D: {bukan_kelipatan}")
    print(f"   Silinder bernilai positif    : {cyl_positif}")
    perbaikan_aksis = {}
    for mata in ("od", "os"):
        m = (df[f"{mata}_cyl"] == 0) & (df[f"{mata}_axis"] != 0)
        perbaikan_aksis[mata] = int(m.sum())
        df.loc[m, f"{mata}_axis"] = 0
    print(f"   Silinder 0 tetapi aksis != 0 (aksis diubah ke 0): {perbaikan_aksis}")
    lap.update(bukan_kelipatan_025=bukan_kelipatan, silinder_positif=cyl_positif,
               aksis_diperbaiki=perbaikan_aksis)

    # e. Nilai ekstrem (tidak dihapus)
    sph = pd.concat([df["od_sph"], df["os_sph"]])
    lap["rentang"] = {"sph_min": sph.min(), "sph_max": sph.max(),
                      "usia_min": df["usia"].min(), "usia_max": df["usia"].max()}
    print(f"e. Rentang sferis: {sph.min():+.2f} D s.d. {sph.max():+.2f} D; "
          f"usia: {df['usia'].min():.0f}-{df['usia'].max():.0f} tahun (dipertahankan)")

    n_sv, n_bf = int((df.label == 0).sum()), int((df.label == 1).sum())
    lap.update(baris_akhir=len(df), single_vision=n_sv, bifokal=n_bf)
    print(f"\nData akhir: {len(df)} baris -> Single Vision {n_sv} "
          f"({n_sv / len(df):.2%}), Bifokal {n_bf} ({n_bf / len(df):.2%})")
    return df.reset_index(drop=True), lap


# =============================================================================
# 3.5 EKSPLORASI DATA
# =============================================================================
def eksplorasi(df, fig_dir, tabel):
    judul("3.5 EKSPLORASI DATA")
    hasil = {}
    sns.set_theme(style="whitegrid")
    warna = ["#4C72B0", "#DD8452"]

    # 3.5.1 Statistik deskriptif (Tabel 3.3)
    desk = df[FITUR_UTAMA].agg(["mean", "std", "min", "median", "max"]).T
    desk.index = [NAMA_TAMPIL[i] for i in desk.index]
    desk.columns = ["Rata-rata", "Std", "Min", "Median", "Maks"]
    tabel["T3.3 Statistik deskriptif"] = desk.round(2)
    print("Tabel 3.3 Statistik deskriptif:\n", desk.round(2).to_string())

    # 3.5.2 Distribusi kelas (Gambar 3.2)
    jml = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bar = ax.bar(NAMA_KELAS, jml.values, color=warna)
    for b, v in zip(bar, jml.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / len(df):.1%})",
                ha="center", va="bottom")
    ax.set_ylabel("Jumlah data")
    ax.set_ylim(0, jml.max() * 1.18)
    ax.set_title("Distribusi kelas jenis lensa")
    simpan_fig(fig, fig_dir / "gambar_3_2_distribusi_kelas.png")

    # 3.5.3 Usia vs jenis lensa (Gambar 3.3, Tabel 3.4)
    med_usia = df.groupby("label")["usia"].median()
    hasil["median_usia"] = {"single_vision": med_usia[0], "bifokal": med_usia[1]}
    hasil["usia_bifokal_termuda"] = df.loc[df.label == 1, "usia"].min()
    print(f"\nMedian usia: Single Vision {med_usia[0]:.0f}, Bifokal {med_usia[1]:.0f}; "
          f"bifokal termuda {hasil['usia_bifokal_termuda']:.0f} tahun")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    data_plot = df.assign(Kelas=df.label.map(dict(enumerate(NAMA_KELAS))))
    sns.boxplot(data=data_plot, x="Kelas", y="usia", hue="Kelas", palette=warna,
                ax=axes[0], legend=False)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Usia (tahun)")
    sns.histplot(data=data_plot, x="usia", hue="Kelas", palette=warna, bins=30,
                 multiple="layer", ax=axes[1])
    axes[1].set_xlabel("Usia (tahun)")
    axes[1].set_ylabel("Jumlah pasien")
    fig.suptitle("Sebaran usia pasien berdasarkan jenis lensa")
    simpan_fig(fig, fig_dir / "gambar_3_3_usia_per_kelas.png")

    ku = kelompok_usia(df["usia"])
    t34 = pd.crosstab(ku.rename("Kelompok usia"), df["label"]).reindex(KELOMPOK_USIA).fillna(0).astype(int)
    t34.columns = NAMA_KELAS
    t34.loc["Total"] = t34.sum()
    t34["Proporsi Bifokal"] = (t34["Bifokal"] / t34.sum(axis=1) * 100).round(1)
    tabel["T3.4 Kelompok usia"] = t34
    print("\nTabel 3.4 Jumlah pasien per kelompok usia:\n", t34.to_string())

    # 3.5.4 Refraksi vs jenis lensa (Gambar 3.4)
    med_sph = df.groupby("label")[["od_sph", "os_sph"]].median()
    sph_pos = (df[["od_sph", "os_sph"]] > 0).any(axis=1).groupby(df.label).mean()
    hasil["median_sph"] = med_sph.rename(index=dict(enumerate(NAMA_KELAS))).to_dict()
    hasil["proporsi_sph_positif_min1_mata"] = {"single_vision": sph_pos[0],
                                                "bifokal": sph_pos[1]}
    print(f"\nMedian Sph SV: OD {med_sph.loc[0, 'od_sph']:+.2f}, OS {med_sph.loc[0, 'os_sph']:+.2f}"
          f" | Bifokal: OD {med_sph.loc[1, 'od_sph']:+.2f}, OS {med_sph.loc[1, 'os_sph']:+.2f}")
    print(f"Sferis positif pada >=1 mata: SV {sph_pos[0]:.1%}, Bifokal {sph_pos[1]:.1%}")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, c in zip(axes, ["od_sph", "os_sph", "od_cyl", "os_cyl"]):
        sns.boxplot(data=data_plot, x="Kelas", y=c, hue="Kelas", palette=warna,
                    ax=ax, legend=False)
        ax.set_title(NAMA_TAMPIL[c])
        ax.set_xlabel("")
        ax.set_ylabel("Dioptri (D)")
    fig.suptitle("Sebaran nilai sferis dan silinder berdasarkan jenis lensa")
    simpan_fig(fig, fig_dir / "gambar_3_4_refraksi_per_kelas.png")

    # 3.5.5 Korelasi (Gambar 3.5)
    kor = df[FITUR_UTAMA + ["label"]].corr(method="pearson")
    kor_tampil = kor.rename(index=NAMA_TAMPIL, columns=NAMA_TAMPIL)
    tabel["G3.5 Korelasi"] = kor_tampil.round(3)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(kor_tampil, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Matriks korelasi antarfitur dan label")
    simpan_fig(fig, fig_dir / "gambar_3_5_korelasi.png")
    hasil["korelasi_dengan_label"] = kor["label"].drop("label").round(3).to_dict()
    hasil["korelasi_od_os"] = {"sph": kor.loc["od_sph", "os_sph"],
                               "cyl": kor.loc["od_cyl", "os_cyl"]}
    print("\nKorelasi Pearson dengan label:",
          {NAMA_TAMPIL[k]: v for k, v in hasil["korelasi_dengan_label"].items()})
    print(f"Korelasi OD-OS: Sph {kor.loc['od_sph', 'os_sph']:.3f}, "
          f"Cyl {kor.loc['od_cyl', 'os_cyl']:.3f}")
    return hasil


# =============================================================================
# PROGRAM UTAMA
# =============================================================================
def main(path_data, sheet, out_dir):
    t_mulai = time.time()
    out_dir = Path(out_dir)
    fig_dir = out_dir / "fig"
    fig_dir.mkdir(parents=True, exist_ok=True)
    H = {}          # seluruh hasil -> hasil.json
    tabel = {}      # seluruh tabel -> tabel_hasil.xlsx

    # ---------------- 3.2 - 3.5 ----------------
    df, H["dataset"] = baca_data(path_data, sheet)
    df, H["pelabelan"] = pelabelan(df)
    df, H["preprocessing"] = preprocessing(df)
    tabel["T3.2 Ringkasan data"] = pd.DataFrame({
        "Tahap": ["Data awal", "Dikurangi: transaksi lensa progresif",
                  "Dikurangi: data kosong atau duplikat identik", "Data akhir"],
        "Jumlah baris": [H["dataset"]["jumlah_baris_awal"],
                         -H["pelabelan"]["progresif_dikeluarkan"],
                         -(H["preprocessing"]["baris_kosong_dihapus"]
                           + H["preprocessing"]["duplikat_identik"]),
                         H["preprocessing"]["baris_akhir"]]})
    H["eksplorasi"] = eksplorasi(df, fig_dir, tabel)

    # ---------------- 3.6 Pemilihan fitur ----------------
    judul("3.6 PEMILIHAN FITUR")
    ada_add = "add" in df.columns
    print(f"Fitur model utama ({len(FITUR_UTAMA)}): {[NAMA_TAMPIL[f] for f in FITUR_UTAMA]}")
    if ada_add:
        akurasi_aturan_add = ((df["add"] > 0).astype(int) == df["label"]).mean()
        salah_aturan_add = int(((df["add"] > 0).astype(int) != df["label"]).sum())
        H["aturan_add"] = {"akurasi": akurasi_aturan_add, "jumlah_salah": salah_aturan_add}
        print(f'Aturan "Add > 0 berarti bifokal": akurasi {akurasi_aturan_add:.2%}, '
              f"salah {salah_aturan_add} dari {len(df)} data -> Add hanya untuk Skenario 3")
    else:
        print("Kolom Add tidak ditemukan -> kelompok fitur dengan Add pada Skenario 3 dilewati")

    # ---------------- 3.7 Pembagian data ----------------
    judul("3.7 PEMBAGIAN DATA (80:20, stratified, random_state=42)")
    idx_tr, idx_te = train_test_split(df.index, test_size=TEST_SIZE, stratify=df["label"],
                                      random_state=RANDOM_STATE)
    tr, te = df.loc[idx_tr], df.loc[idx_te]
    X_tr, X_te = tr[FITUR_UTAMA], te[FITUR_UTAMA]
    y_tr, y_te = tr["label"].values, te["label"].values
    H["pembagian"] = {"latih": len(tr), "latih_bifokal": int(y_tr.sum()),
                      "uji": len(te), "uji_bifokal": int(y_te.sum())}
    print(f"Data latih: {len(tr)} baris ({y_tr.sum()} bifokal) | "
          f"Data uji: {len(te)} baris ({y_te.sum()} bifokal)")

    # ---------------- Skenario 1: hyperparameter bawaan ----------------
    judul("SKENARIO 1: HYPERPARAMETER BAWAAN")
    dt1 = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_tr, y_tr)
    rf1 = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1).fit(X_tr, y_tr)
    h_dt1 = evaluasi(dt1, X_tr, y_tr, X_te, y_te)
    h_rf1 = evaluasi(rf1, X_tr, y_tr, X_te, y_te)
    h_dt1.update(kedalaman=dt1.get_depth(), jumlah_daun=dt1.get_n_leaves())
    cetak_metrik("Decision Tree S1", h_dt1)
    cetak_metrik("Random Forest S1", h_rf1)
    print(f"Kedalaman DT: {dt1.get_depth()}, jumlah daun: {dt1.get_n_leaves()}")

    # ---------------- Skenario 2: Grid Search ----------------
    judul("SKENARIO 2: OPTIMASI HYPERPARAMETER (GridSearchCV, stratified 5-fold, F1)")
    cv = StratifiedKFold(n_splits=5, shuffle=CV_SHUFFLE,
                         random_state=RANDOM_STATE if CV_SHUFFLE else None)
    gs = {}
    for nama, est, grid in [("DT", DecisionTreeClassifier(random_state=RANDOM_STATE), GRID_DT),
                            ("RF", RandomForestClassifier(random_state=RANDOM_STATE), GRID_RF)]:
        n_komb = int(np.prod([len(v) for v in grid.values()]))
        print(f"{nama}: {n_komb} kombinasi x 5 fold = {n_komb * 5} pelatihan ...", flush=True)
        t0 = time.time()
        g = GridSearchCV(est, grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
        durasi = time.time() - t0
        gs[nama] = g
        cvr = pd.DataFrame(g.cv_results_).sort_values("rank_test_score", kind="stable")
        top5 = cvr[[f"param_{k}" for k in grid] + ["mean_test_score"]].head(5).reset_index(drop=True)
        top5.columns = list(grid) + ["F1 validasi"]
        top5.insert(0, "No.", range(1, 6))
        top5["F1 validasi"] = top5["F1 validasi"].round(4)
        for k in grid:                                   # None tampil sebagai "None"
            top5[k] = [_teks_param(v) for v in cvr[f"param_{k}"].head(5).astype(object)]
        tabel[f"T4.{2 if nama == 'DT' else 3} Top5 {nama}"] = top5
        H[f"gridsearch_{nama}"] = {"jumlah_kombinasi": n_komb, "durasi_detik": durasi,
                                   "param_terbaik": g.best_params_,
                                   "f1_validasi_terbaik": g.best_score_,
                                   "top5": top5.to_dict(orient="records")}
        print(f"   selesai {durasi:.1f} detik | terbaik: {g.best_params_} "
              f"(F1 validasi {g.best_score_:.4f})")
        print(top5.to_string(index=False))

    dt2, rf2 = gs["DT"].best_estimator_, gs["RF"].best_estimator_
    h_dt2 = evaluasi(dt2, X_tr, y_tr, X_te, y_te)
    h_rf2 = evaluasi(rf2, X_tr, y_tr, X_te, y_te)
    h_dt2.update(kedalaman=dt2.get_depth(), jumlah_daun=dt2.get_n_leaves())
    print()
    cetak_metrik("Decision Tree S2", h_dt2)
    cetak_metrik("Random Forest S2", h_rf2)
    print(f"Kedalaman DT: {dt2.get_depth()}, jumlah daun: {dt2.get_n_leaves()}")

    tabel["T4.1 & T4.4 Skenario 1-2"] = pd.DataFrame(
        {n: {"Accuracy data latih": h["accuracy_latih"], "Accuracy data uji": h["accuracy"],
             "Precision": h["precision"], "Recall": h["recall"], "F1-score": h["f1"],
             "AUC": h["auc"]}
         for n, h in [("DT Skenario 1", h_dt1), ("DT Skenario 2", h_dt2),
                      ("RF Skenario 1", h_rf1), ("RF Skenario 2", h_rf2)]}).round(4)

    # ---------------- Aturan ambang usia ----------------
    judul("PEMBANDING: ATURAN AMBANG USIA (dipilih dari data latih, maks. F1)")
    kandidat = np.sort(tr["usia"].unique())
    f1_kandidat = [f1_score(y_tr, (tr["usia"] >= t).astype(int)) for t in kandidat]
    ambang = kandidat[int(np.argmax(f1_kandidat))]
    pred_usia = (te["usia"] >= ambang).astype(int).values
    h_usia = {"ambang": ambang, "accuracy": accuracy_score(y_te, pred_usia),
              "precision": precision_score(y_te, pred_usia), "recall": recall_score(y_te, pred_usia),
              "f1": f1_score(y_te, pred_usia), "f1_latih": max(f1_kandidat)}
    print(f"Ambang terbaik: usia >= {ambang:g} tahun (F1 latih {max(f1_kandidat):.4f})")
    print(f"Data uji: acc={h_usia['accuracy']:.4f} prec={h_usia['precision']:.4f} "
          f"rec={h_usia['recall']:.4f} f1={h_usia['f1']:.4f}")

    # ---------------- Decision Tree dangkal ----------------
    judul("DECISION TREE DANGKAL (kedalaman 3 dan 4)")
    dangkal, h_dangkal = {}, {}
    for d in (3, 4):
        m = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE).fit(X_tr, y_tr)
        dangkal[d] = m
        h_dangkal[d] = evaluasi(m, X_tr, y_tr, X_te, y_te)
        cetak_metrik(f"DT kedalaman {d}", h_dangkal[d])
    teks_pohon = export_text(dangkal[3], feature_names=[NAMA_TAMPIL[f] for f in FITUR_UTAMA],
                             show_weights=True, decimals=3)
    (out_dir / "pohon_kedalaman3.txt").write_text(
        "Decision Tree kedalaman 3 (weights = [jumlah Single Vision, jumlah Bifokal])\n\n"
        + teks_pohon, encoding="utf-8")
    fitur_dipakai = sorted({FITUR_UTAMA[i] for i in dangkal[3].tree_.feature if i >= 0})
    print(f"Fitur yang dipakai pohon kedalaman 3: {[NAMA_TAMPIL[f] for f in fitur_dipakai]}, "
          f"daun: {dangkal[3].get_n_leaves()}")
    print(teks_pohon)

    tabel["T4.6 Model vs DT dangkal vs usia"] = pd.DataFrame(
        [[f"Aturan usia ≥ {ambang:g} tahun", h_usia["accuracy"], h_usia["precision"],
          h_usia["recall"], h_usia["f1"]]]
        + [[f"Decision Tree kedalaman {d}", h_dangkal[d]["accuracy"], h_dangkal[d]["precision"],
            h_dangkal[d]["recall"], h_dangkal[d]["f1"]] for d in (3, 4)]
        + [[f"Decision Tree Skenario 2 (kedalaman {dt2.get_depth()})", h_dt2["accuracy"],
            h_dt2["precision"], h_dt2["recall"], h_dt2["f1"]],
           ["Random Forest Skenario 2", h_rf2["accuracy"], h_rf2["precision"],
            h_rf2["recall"], h_rf2["f1"]]],
        columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"]).round(4)

    # ---------------- Uji McNemar (Tabel 4.5) ----------------
    judul("UJI McNEMAR (alpha = 0,05)")
    pasangan = [("DT Skenario 1 vs RF Skenario 1", h_dt1["_pred"], h_rf1["_pred"]),
                ("DT Skenario 2 vs RF Skenario 2", h_dt2["_pred"], h_rf2["_pred"]),
                ("DT Skenario 1 vs DT Skenario 2", h_dt1["_pred"], h_dt2["_pred"]),
                ("RF Skenario 1 vs RF Skenario 2", h_rf1["_pred"], h_rf2["_pred"]),
                ("Aturan usia vs DT Skenario 2", pred_usia, h_dt2["_pred"]),
                ("Aturan usia vs RF Skenario 2", pred_usia, h_rf2["_pred"])]
    H["mcnemar"] = {}
    for nama, pa, pb in pasangan:
        r = mcnemar(y_te, pa, pb)
        H["mcnemar"][nama] = r
        ket = "signifikan" if r["p"] < 0.05 else "tidak signifikan"
        print(f"{nama:<32} b={r['b']:>3} c={r['c']:>3} chi2={r['chi2']:6.2f} "
              f"p={r['p']:.3f} ({ket})")
    tabel["T4.5 McNemar"] = pd.DataFrame(
        [{"Pasangan model (A vs B)": k, "b": v["b"], "c": v["c"],
          "chi2": round(v["chi2"], 2), "p": round(v["p"], 3)} for k, v in H["mcnemar"].items()])

    # ---------------- Repeated stratified CV 10 x 5 ----------------
    judul("KESTABILAN: REPEATED STRATIFIED 5-FOLD x 10 (data latih)")
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    H["repeated_cv"] = {}
    for nama, m in [("DT Skenario 2", dt2), ("RF Skenario 2", rf2)]:
        sk = cross_val_score(clone(m), X_tr, y_tr, scoring="f1", cv=rcv, n_jobs=-1)
        H["repeated_cv"][nama] = {"mean": sk.mean(), "std": sk.std(ddof=1), "n": len(sk)}
        print(f"{nama}: F1 = {sk.mean():.3f} ± {sk.std(ddof=1):.3f} ({len(sk)} nilai)")

    # ---------------- Kepentingan fitur (Tabel 4.7) ----------------
    judul("KEPENTINGAN FITUR: MDI + PERMUTATION IMPORTANCE (20 pengulangan, data uji, F1)")
    imp = pd.DataFrame(index=FITUR_UTAMA)
    imp["MDI DT"] = dt2.feature_importances_
    imp["MDI RF"] = rf2.feature_importances_
    for nama, m in [("PI DT", dt2), ("PI RF", rf2)]:
        pi = permutation_importance(m, X_te, y_te, scoring="f1", n_repeats=20,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        imp[nama] = pi.importances_mean
        imp[nama + " std"] = pi.importances_std
    imp = imp.sort_values("PI RF", ascending=False)
    imp_tampil = imp.rename(index=NAMA_TAMPIL)
    tabel["T4.7 Kepentingan fitur"] = imp_tampil.round(3)
    H["kepentingan_fitur"] = imp_tampil.round(4).to_dict(orient="index")
    print(imp_tampil[["MDI DT", "MDI RF", "PI DT", "PI RF"]].round(3).to_string())

    # ---------------- Skenario 3: kelompok fitur ----------------
    judul("SKENARIO 3: PENGARUH KELOMPOK FITUR DAN NILAI ADISI")
    kelompok = {"Usia saja": ["usia"], "Refraksi saja": FITUR_REFRAKSI,
                "Usia + refraksi": FITUR_UTAMA}
    if ada_add:
        kelompok["Usia + refraksi + Add"] = FITUR_UTAMA + ["add"]
    H["skenario3"], baris_s3 = {}, []
    for nama_k, fitur in kelompok.items():
        hk = {}
        for alg, terbaik in [("DT", dt2), ("RF", rf2)]:
            m = clone(terbaik).fit(tr[fitur], y_tr)
            hk[alg] = evaluasi(m, tr[fitur], y_tr, te[fitur], y_te)
            if alg == "RF" and "add" in fitur:
                mdi = dict(zip(fitur, m.feature_importances_))
                H["mdi_rf_dengan_add"] = {NAMA_TAMPIL[k]: float(v) for k, v in mdi.items()}
        identik = bool((hk["DT"]["_pred"] == hk["RF"]["_pred"]).all())
        H["skenario3"][nama_k] = {"DT": ringkas(hk["DT"]), "RF": ringkas(hk["RF"]),
                                  "prediksi_identik": identik}
        baris_s3.append([nama_k, hk["DT"]["f1"], hk["RF"]["f1"], hk["DT"]["auc"], hk["RF"]["auc"]])
        print(f"{nama_k:<24} F1 DT={hk['DT']['f1']:.4f}  F1 RF={hk['RF']['f1']:.4f}  "
              f"AUC DT={hk['DT']['auc']:.3f}  AUC RF={hk['RF']['auc']:.3f}"
              + ("  (prediksi DT dan RF identik)" if identik else ""))
    s3 = pd.DataFrame(baris_s3, columns=["Kelompok fitur", "F1 DT", "F1 RF", "AUC DT", "AUC RF"])
    tabel["T4.8 Skenario 3"] = s3.round(4)
    if "mdi_rf_dengan_add" in H:
        print("MDI Random Forest dengan Add:",
              {k: round(float(v), 3) for k, v in sorted(H["mdi_rf_dengan_add"].items(),
                                                  key=lambda x: -x[1])})

    # ---------------- Analisis kesalahan per kelompok usia (Tabel 4.9) ----------------
    judul("ANALISIS KESALAHAN PER KELOMPOK USIA (Skenario 2, data uji)")
    ku_te = kelompok_usia(te["usia"]).values
    salah_dt = h_dt2["_pred"] != y_te
    salah_rf = h_rf2["_pred"] != y_te
    err = pd.DataFrame({"kelompok": ku_te, "bifokal": y_te, "salah_dt": salah_dt,
                        "salah_rf": salah_rf, "salah_keduanya": salah_dt & salah_rf})
    t49 = err.groupby("kelompok").agg(**{
        "Jumlah data": ("bifokal", "size"), "Bifokal": ("bifokal", "sum"),
        "Salah DT": ("salah_dt", "sum"), "Salah RF": ("salah_rf", "sum"),
        "Salah keduanya": ("salah_keduanya", "sum")}).reindex(KELOMPOK_USIA).fillna(0).astype(int)
    t49.loc["Total"] = t49.sum()
    tabel["T4.9 Kesalahan per usia"] = t49
    H["kesalahan_per_usia"] = t49.to_dict(orient="index")
    print(t49.to_string())

    m4059 = ku_te == "40–59"
    fn_rf = te[m4059 & (y_te == 1) & (h_rf2["_pred"] == 0)]
    fp_rf = te[m4059 & (y_te == 0) & (h_rf2["_pred"] == 1)]
    H["detail_40_59_rf"] = {
        "false_negative": {"jumlah": len(fn_rf), "median_od_sph": fn_rf["od_sph"].median(),
                           "median_usia": fn_rf["usia"].median()},
        "false_positive": {"jumlah": len(fp_rf), "median_od_sph": fp_rf["od_sph"].median(),
                           "median_usia": fp_rf["usia"].median()}}
    print(f"\nKelompok 40–59 (Random Forest):\n"
          f"  Bifokal gagal dikenali (FN): {len(fn_rf)} pasien, median OD Sph "
          f"{fn_rf['od_sph'].median():+.2f} D, median usia {fn_rf['usia'].median():.0f}\n"
          f"  SV diprediksi bifokal  (FP): {len(fp_rf)} pasien, median OD Sph "
          f"{fp_rf['od_sph'].median():+.2f} D, median usia {fp_rf['usia'].median():.0f}")

    # ---------------- Grafik Bab 4 ----------------
    judul("MEMBUAT GRAFIK BAB 4")
    sns.set_theme(style="white")

    def gambar_cm(h_a, h_b, judul_a, judul_b, nama_file, judul_fig):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, h, jd in [(axes[0], h_a, judul_a), (axes[1], h_b, judul_b)]:
            sns.heatmap(np.array(h["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                        cbar=False, xticklabels=NAMA_KELAS, yticklabels=NAMA_KELAS, ax=ax,
                        annot_kws={"size": 13})
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            ax.set_title(jd)
        fig.suptitle(judul_fig)
        simpan_fig(fig, fig_dir / nama_file)

    gambar_cm(h_dt1, h_rf1, "Decision Tree", "Random Forest",
              "gambar_4_1_confusion_matrix_s1.png", "Confusion matrix Skenario 1")
    gambar_cm(h_dt2, h_rf2, "Decision Tree", "Random Forest",
              "gambar_4_2_confusion_matrix_s2.png", "Confusion matrix Skenario 2")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for nama, h, gaya in [("DT Skenario 1", h_dt1, "--"), ("RF Skenario 1", h_rf1, "--"),
                          ("DT Skenario 2", h_dt2, "-"), ("RF Skenario 2", h_rf2, "-")]:
        fpr, tpr, _ = roc_curve(y_te, h["_proba"])
        ax.plot(fpr, tpr, gaya, lw=1.8, label=f"{nama} (AUC = {h['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC model Skenario 1 dan Skenario 2")
    ax.legend(loc="lower right")
    simpan_fig(fig, fig_dir / "gambar_4_3_roc.png")

    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(dangkal[3], feature_names=[NAMA_TAMPIL[f] for f in FITUR_UTAMA],
              class_names=NAMA_KELAS, filled=True, rounded=True, impurity=False,
              fontsize=10, ax=ax)
    ax.set_title("Struktur Decision Tree kedalaman 3")
    simpan_fig(fig, fig_dir / "gambar_4_4_pohon_kedalaman3.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    urut = imp_tampil.sort_values("PI DT").index
    for ax, (judul_ax, kol) in zip(axes, [("Mean decrease in impurity (MDI)", ["MDI DT", "MDI RF"]),
                                          ("Permutation importance (penurunan F1)", ["PI DT", "PI RF"])]):
        imp_tampil.loc[urut, kol].rename(columns=lambda c: c.split()[1]).plot.barh(
            ax=ax, color=["#4C72B0", "#55A868"], width=0.75)
        ax.set_title(judul_ax)
        ax.legend(ax.containers, ["Decision Tree", "Random Forest"], loc="lower right")
        ax.axvline(0, color="black", lw=0.8)
    fig.suptitle("Nilai kepentingan fitur model Skenario 2")
    simpan_fig(fig, fig_dir / "gambar_4_5_kepentingan_fitur.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(s3))
    for i, (kol, lbl, wr) in enumerate([("F1 DT", "Decision Tree", "#4C72B0"),
                                        ("F1 RF", "Random Forest", "#55A868")]):
        b = ax.bar(x + (i - 0.5) * 0.38, s3[kol] * 100, 0.38, label=lbl, color=wr)
        ax.bar_label(b, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, s3["Kelompok fitur"])
    ax.set_ylabel("F1-score (%)")
    ax.set_ylim(0, 110)
    ax.set_title("F1-score kedua algoritma pada setiap kelompok fitur")
    ax.legend(loc="upper left")
    simpan_fig(fig, fig_dir / "gambar_4_6_skenario3.png")

    t49_k = t49.loc[KELOMPOK_USIA]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (kol, lbl, wr) in enumerate([("Salah DT", "Decision Tree", "#4C72B0"),
                                        ("Salah RF", "Random Forest", "#55A868")]):
        persen = t49_k[kol] / t49_k["Jumlah data"].replace(0, np.nan) * 100
        b = ax.bar(np.arange(4) + (i - 0.5) * 0.38, persen.fillna(0), 0.38, label=lbl, color=wr)
        ax.bar_label(b, labels=t49_k[kol].astype(str), fontsize=9)
    ax.set_xticks(np.arange(4), KELOMPOK_USIA)
    ax.set_xlabel("Kelompok usia (tahun)")
    ax.set_ylabel("Persentase kesalahan (%)")
    ax.set_title("Persentase kesalahan prediksi per kelompok usia")
    ax.legend()
    simpan_fig(fig, fig_dir / "gambar_4_7_kesalahan_per_usia.png")
    print(f"Grafik disimpan di: {fig_dir}")

    # ---------------- Simpan hasil ----------------
    H["skenario1"] = {"DT": ringkas(h_dt1), "RF": ringkas(h_rf1)}
    H["skenario2"] = {"DT": ringkas(h_dt2), "RF": ringkas(h_rf2)}
    H["aturan_usia"] = h_usia
    H["dt_dangkal"] = {f"kedalaman_{d}": ringkas(h) for d, h in h_dangkal.items()}
    H["kesalahan_sama_s2"] = {"salah_dt": int(salah_dt.sum()), "salah_rf": int(salah_rf.sum()),
                              "salah_keduanya": int((salah_dt & salah_rf).sum())}
    H["durasi_total_detik"] = time.time() - t_mulai

    with open(out_dir / "hasil.json", "w", encoding="utf-8") as f:
        json.dump(H, f, cls=_Encoder, indent=2, ensure_ascii=False)
    with pd.ExcelWriter(out_dir / "tabel_hasil.xlsx") as w:
        for nama, t in tabel.items():
            t.to_excel(w, sheet_name=nama[:31], index=not isinstance(t.index, pd.RangeIndex))

    judul("SELESAI")
    print(f"Durasi total : {H['durasi_total_detik']:.1f} detik")
    print(f"Hasil        : {out_dir / 'hasil.json'}")
    print(f"Tabel        : {out_dir / 'tabel_hasil.xlsx'}")
    print(f"Grafik       : {fig_dir}")


# =============================================================================
# DATA SINTETIS (hanya untuk uji coba kode, BUKAN data penelitian)
# =============================================================================
def buat_data_demo(path, n=6101, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    kel = rng.choice(4, size=n, p=[0.19, 0.35, 0.29, 0.17])
    usia = np.select([kel == 0, kel == 1, kel == 2],
                     [rng.integers(3, 18, n), rng.integers(18, 40, n), rng.integers(40, 60, n)],
                     rng.integers(60, 89, n))
    q = lambda v: np.round(v * 4) / 4
    od_sph = np.clip(q(np.where(usia < 40, rng.normal(-2.2, 2.2, n), rng.normal(0.3, 2.0, n))), -17, 13)
    os_sph = np.clip(q(od_sph + rng.normal(0, 0.45, n)), -17, 13)
    od_cyl = np.where(rng.random(n) < 0.3, 0, -q(np.abs(rng.normal(0, 1.0, n))))
    os_cyl = np.where(rng.random(n) < 0.3, 0, -q(np.abs(rng.normal(0, 1.0, n))))
    od_axis = np.where(od_cyl == 0, 0, rng.integers(0, 181, n))
    os_axis = np.where(os_cyl == 0, 0, rng.integers(0, 181, n))
    logit = 0.28 * (usia - 47) + 0.45 * (od_sph + os_sph) / 2 + rng.normal(0, 1.2, n)
    multifokal = (rng.random(n) < 1 / (1 + np.exp(-logit))) & (usia >= 36)
    progresif = multifokal & (rng.random(n) < 0.39)
    jenis = np.where(progresif, "Progresif",
                     np.where(multifokal, rng.choice(["Bifokal Kryptok", "Bifokal Flattop"], n),
                              "Single Vision"))
    add = np.where(multifokal, np.clip(q(0.75 + (usia - 40) * 0.06 + rng.normal(0, 0.2, n)), 0.75, 3.0), 0)
    bulan = rng.choice(["Januari", "Februari", "Maret", "April", "Mei", "Juni"], n,
                       p=[1126, 909, 750, 1117, 1101, 1098] / np.float64(6101))
    pd.DataFrame({
        "No": np.arange(1, n + 1), "Kode Pasien": [f"KP{i:05d}" for i in range(1, n + 1)],
        "No BPJS": [f"000{rng.integers(1e8, 1e9)}****" for _ in range(n)],
        "Nama": [f"Pasien {i}" for i in range(1, n + 1)], "Bulan": bulan,
        "Tgl Faktur": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 181, n), "D"),
        "Jenis Kelamin": rng.choice(["Perempuan", "Laki-laki"], n, p=[0.642, 0.358]),
        "Usia": usia, "OD Sph": od_sph, "OD Cyl": od_cyl, "OD Axis": od_axis,
        "OS Sph": os_sph, "OS Cyl": os_cyl, "OS Axis": os_axis, "Add": add,
        "PD": rng.integers(54, 70, n), "Frame": rng.choice(["Frame A", "Frame B"], n),
        "Lensa (Merk/Bahan)": rng.choice(["CR-39", "Polikarbonat"], n), "Jenis Lensa": jenis,
    }).to_excel(path, index=False)
    print(f"Data sintetis dibuat: {path} ({n} baris). Angka hasil TIDAK sama dengan naskah.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pengolahan data skripsi DT vs RF (Optik Perkasa)")
    ap.add_argument("--data", help="path berkas Excel/CSV data penjualan BPJS")
    ap.add_argument("--sheet", default=0, help="nama atau indeks sheet Excel (bawaan: 0)")
    ap.add_argument("--out", default="hasil", help="folder keluaran (bawaan: hasil)")
    ap.add_argument("--demo", action="store_true", help="jalankan dengan data sintetis")
    a = ap.parse_args()
    sheet = int(a.sheet) if str(a.sheet).isdigit() else a.sheet
    if a.demo:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        a.data = str(Path(a.out) / "data_demo.xlsx")
        buat_data_demo(a.data)
    if not a.data:
        ap.error("berikan --data <berkas.xlsx> atau --demo")
    main(a.data, sheet, a.out)
