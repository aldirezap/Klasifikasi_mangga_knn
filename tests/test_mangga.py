import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mangga import data, fitur  # noqa: E402
from mangga.knn import KNN, evaluasi  # noqa: E402


def foto(warna=(40, 180, 230), sumbu=(180, 120)):
    """Elips berwarna di latar terang sebagai pengganti foto mangga."""
    acak = np.random.RandomState(0)
    img = np.full((480, 640, 3), 235, np.uint8)
    cv2.ellipse(img, (320, 240), sumbu, 0, 0, 360, warna, -1)
    return np.clip(img + acak.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("warna", [(40, 180, 230), (50, 140, 70), (40, 60, 190)])
def test_mangga_ditemukan(warna):
    assert np.allclose(fitur.cari_mangga(foto(warna)), [140, 120, 360, 240], atol=8)


def test_latar_kosong_ditolak():
    with pytest.raises(fitur.ManggaTidakDitemukan):
        fitur.ekstrak(foto(sumbu=(1, 1)))


def test_fitur_bentuk_dan_warna():
    v, _ = fitur.ekstrak(foto())
    n = dict(zip(fitur.NAMA_FITUR, v))
    assert np.isfinite(v).all() and len(v) == 10
    assert n["eccentricity"] == pytest.approx(np.sqrt(1 - (2 / 3) ** 2), abs=0.03)
    assert 20 <= n["hue"] <= 25


def test_dataset():
    X, y = data.muat_dataset()
    assert X.shape == (739, 10) and np.isfinite(X).all()
    assert sorted(set(y)) == data.JENIS
    assert X[:, 6].max() < 1


def test_knn_manual():
    X = np.array([[0., 0], [0, 1], [1, 0], [9, 9], [9, 8], [8, 9]])
    m = KNN(3, "Euclidean").latih(X, list("aaabbb"))
    assert m.prediksi([0.2, 0.2]).label == "a"
    h = m.prediksi([8.8, 8.8])
    assert h.label == "b" and h.keyakinan == pytest.approx(1) and not h.asing
    assert m.prediksi([99, 99]).asing


def test_k_tidak_valid():
    with pytest.raises(ValueError):
        KNN(9).latih(np.zeros((3, 2)), list("abc"))


@pytest.mark.parametrize("metrik", ["Manhattan", "Euclidean"])
def test_akurasi(metrik):
    akurasi, _, cm = evaluasi(*data.muat_dataset(), 5, metrik)
    print(metrik, akurasi)
    assert cm.sum() == 739 and akurasi > 0.70


def test_simpan_sampel(tmp_path):
    path = tmp_path / "méngga" / "s.csv"
    path.parent.mkdir()
    v, (x, y, w, h) = fitur.ekstrak(foto())
    for label in ("Kesar", "Aafush"):
        data.tambah_sampel(v, label, foto()[y:y + h, x:x + w], path)
    X, yy = data.muat_sampel(path)
    assert np.allclose(X[0], v, rtol=1e-12) and yy.tolist() == ["Kesar", "Aafush"]
    gambar = list(path.with_suffix("").glob("*.png"))
    assert len(gambar) == 2 and fitur.baca_gambar(gambar[0]).shape == (h, w, 3)
