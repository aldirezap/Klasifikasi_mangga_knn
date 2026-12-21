"""Pemuatan dataset dan penyimpanan sampel baru dari kamera."""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .fitur import GLCM, NAMA_FITUR, simpan_gambar

AKAR = Path(__file__).resolve().parent.parent
DATASET = AKAR / "dataset" / "dataset_knn.xlsx"
SAMPEL = AKAR / "dataset" / "sampel_kamera.csv"
JENIS = ["Aafush", "Dasheri", "Jamadar", "Kesar", "Rajapuri", "Totapuri"]


def muat_dataset(path=DATASET):
    """Kembalikan (X, y) dari Excel lama, tanpa baris duplikat."""
    df = pd.read_excel(path)
    X = pd.DataFrame({n: df[[f"{n} {a}" for a in (0, 45, 90, 135)]].mean(axis=1) for n in GLCM})
    # Di file lama judul kedua kolom bentuk tertukar: kolom "metric" berisi
    # eccentricity. Kolom satunya (metric asli) rusak dan tidak dipakai.
    X["eccentricity"] = df["metric"]
    X["hue"], X["saturation"], X["value"] = df["hue"], df["saturation"], df["values"]
    unik = ~X.duplicated()
    return X.loc[unik, NAMA_FITUR].to_numpy(float), df.loc[unik, "label"].to_numpy(str)


def muat_sampel(path=SAMPEL):
    """Kembalikan (X, y) sampel yang ditambahkan pengguna; kosong bila belum ada."""
    if not Path(path).exists():
        return np.empty((0, len(NAMA_FITUR))), np.empty(0, str)
    df = pd.read_csv(path)
    return df[NAMA_FITUR].to_numpy(float), df["label"].to_numpy(str)


def tambah_sampel(vektor, label, crop, path=SAMPEL):
    """Simpan satu sampel berlabel beserta gambar crop-nya."""
    path = Path(path)
    folder = path.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    nama = f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    simpan_gambar(folder / nama, crop)
    baru = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        tulis = csv.writer(f)
        if baru:
            tulis.writerow(["gambar"] + NAMA_FITUR + ["label"])
        tulis.writerow([nama] + [repr(float(v)) for v in vektor] + [label])
