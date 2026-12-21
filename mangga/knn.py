"""KNN yang ditulis manual, dengan standardisasi dan voting berbobot jarak."""
from dataclasses import dataclass

import numpy as np

METRIK = ("Manhattan", "Euclidean")


@dataclass
class Hasil:
    label: str
    keyakinan: float   # porsi suara berbobot, 0-1 (bukan probabilitas)
    suara: dict        # label -> porsi suara
    tetangga: list     # [(label, jarak), ...] dari yang terdekat
    asing: bool        # True bila jauh dari semua data latih


class KNN:
    def __init__(self, k=5, metrik="Manhattan"):
        if metrik not in METRIK:
            raise ValueError(f"Metrik tidak dikenal: {metrik}")
        self.k, self.metrik = k, metrik

    def latih(self, X, y):
        if not 1 <= self.k <= len(X):
            raise ValueError(f"K harus antara 1 dan {len(X)}")
        self.rata, self.std = X.mean(axis=0), X.std(axis=0)
        self.std[self.std == 0] = 1
        self.X, self.y = (X - self.rata) / self.std, np.asarray(y)
        self.kelas = sorted(set(self.y.tolist()))
        # Batas "asing": persentil 99 jarak tiap data latih ke tetangga terdekatnya.
        self.batas = np.inf
        if len(X) > 1:
            d = [np.partition(self._jarak(v), 1)[1] for v in self.X]
            self.batas = float(np.percentile(d, 99))
        return self

    def _jarak(self, v):
        beda = self.X - v
        if self.metrik == "Manhattan":
            return np.abs(beda).sum(axis=1)
        return np.sqrt((beda ** 2).sum(axis=1))

    def prediksi(self, x):
        d = self._jarak((np.asarray(x, float) - self.rata) / self.std)
        dekat = np.argsort(d, kind="stable")[:self.k]
        bobot = 1 / (d[dekat] + 1e-9)
        bobot /= bobot.sum()
        suara = {c: float(bobot[self.y[dekat] == c].sum()) for c in self.kelas}
        label = max(suara, key=suara.get)
        return Hasil(label, suara[label], suara,
                     [(str(self.y[i]), float(d[i])) for i in dekat],
                     bool(d[dekat[0]] > self.batas))


def evaluasi(X, y, k, metrik, lipatan=5, seed=5):
    """Cross-validation berstrata. Kembalikan (akurasi, kelas, confusion matrix)."""
    acak = np.random.RandomState(seed)
    y = np.asarray(y)
    kelas = sorted(set(y.tolist()))
    nomor = np.empty(len(y), int)
    for c in kelas:
        idx = acak.permutation(np.flatnonzero(y == c))
        nomor[idx] = np.arange(len(idx)) % lipatan
    cm = np.zeros((len(kelas), len(kelas)), int)
    for f in range(lipatan):
        uji = nomor == f
        if not uji.any():
            continue
        model = KNN(k, metrik).latih(X[~uji], y[~uji])
        for v, asli in zip(X[uji], y[uji]):
            cm[kelas.index(asli), kelas.index(model.prediksi(v).label)] += 1
    return cm.trace() / cm.sum(), kelas, cm
