"""Segmentasi mangga dan ekstraksi fitur (GLCM, bentuk, HSV)."""
import math

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

GLCM = ["correlation", "homogeneity", "dissimilarity", "contrast", "energy", "ASM"]
NAMA_FITUR = GLCM + ["eccentricity", "hue", "saturation", "value"]

# GLCM memakai jarak 5 piksel sehingga peka terhadap ukuran gambar. Sisi panjang
# crop di dataset asli umumnya 650-1000 piksel, jadi semua crop disamakan ke sini.
SISI_CROP = 850
SISI_MASK = 400
KONTRAS_MIN = 12  # beda warna minimum objek terhadap latar


class ManggaTidakDitemukan(Exception):
    """Tidak ada objek yang cukup jelas di dalam gambar."""


def baca_gambar(path):
    """Seperti cv2.imread, tetapi aman untuk path berkarakter non-ASCII di Windows."""
    try:
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        img = None
    if img is None:
        raise ValueError(f"Gambar tidak dapat dibaca: {path}")
    return img


def simpan_gambar(path, img):
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Gambar gagal disimpan")
    data.tofile(str(path))


def cari_mangga(img):
    """Kembalikan kotak (x, y, w, h) objek terbesar yang berbeda dari warna latar.

    Warna latar diperkirakan dari tepi gambar, jadi tidak bergantung pada ambang
    kecerahan tetap (mangga kuning terang tetap terdeteksi di kertas putih).
    """
    H, W = img.shape[:2]
    skala = min(1.0, SISI_MASK / max(H, W))
    kecil = cv2.resize(img, (max(1, round(W * skala)), max(1, round(H * skala))),
                       interpolation=cv2.INTER_AREA)
    h, w = kecil.shape[:2]
    if min(h, w) < 20:
        raise ManggaTidakDitemukan("Gambar terlalu kecil.")

    lab = cv2.cvtColor(cv2.GaussianBlur(kecil, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 0.5  # kurangi pengaruh bayangan
    t = max(2, min(h, w) // 25)
    tepi = np.concatenate([lab[:t].reshape(-1, 3), lab[-t:].reshape(-1, 3),
                           lab[:, :t].reshape(-1, 3), lab[:, -t:].reshape(-1, 3)])
    beda = np.linalg.norm(lab - np.median(tepi, axis=0), axis=2)
    beda = np.clip(beda, 0, 255).astype(np.uint8)
    ambang, _ = cv2.threshold(beda, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (beda > max(ambang, KONTRAS_MIN)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    kontur = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not kontur:
        raise ManggaTidakDitemukan("Mangga tidak terlihat. Pakai latar polos yang terang.")
    terbesar = max(kontur, key=cv2.contourArea)
    if cv2.contourArea(terbesar) < 0.04 * h * w:
        raise ManggaTidakDitemukan("Objek terlalu kecil. Dekatkan mangga ke kamera.")

    x, y, bw, bh = cv2.boundingRect(terbesar)
    x0, y0 = int(x / skala), int(y / skala)
    x1, y1 = min(W, math.ceil((x + bw) / skala)), min(H, math.ceil((y + bh) / skala))
    return x0, y0, x1 - x0, y1 - y0


def fitur_dari_crop(crop):
    """Hitung vektor fitur dari crop BGR, dengan urutan sesuai NAMA_FITUR."""
    h, w = crop.shape[:2]
    eccentricity = math.sqrt(1 - (min(h, w) / max(h, w)) ** 2)

    s = SISI_CROP / max(h, w)
    crop = cv2.resize(crop, (max(8, round(w * s)), max(8, round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sudut = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(gray, [5], sudut, levels=256, symmetric=True, normed=True)
    tekstur = [float(graycoprops(glcm, n)[0].mean()) for n in GLCM]

    H, S, V = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    modus = int(np.bincount(H.ravel()).argmax())
    hue = float(H.mean()) if modus == 0 else float(modus)
    return np.array(tekstur + [eccentricity, hue, float(S.mean()), float(V.mean())])


def ekstrak(img):
    """Cari mangga lalu kembalikan (vektor fitur, kotak)."""
    x, y, w, h = kotak = cari_mangga(img)
    return fitur_dari_crop(img[y:y + h, x:x + w]), kotak
