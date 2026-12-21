"""Aplikasi klasifikasi jenis mangga (KNN) dengan kamera. Jalankan: python app.py"""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from mangga.data import JENIS, muat_dataset, muat_sampel, tambah_sampel
from mangga.fitur import ManggaTidakDitemukan, baca_gambar, ekstrak
from mangga.kamera import Kamera
from mangga.knn import KNN, METRIK, evaluasi

LATAR, PANEL, TEKS, REDUP = "#f6f4ee", "#ffffff", "#23301f", "#667060"
AKSEN, PERINGATAN = "#2f6b3a", "#a34a00"
HIJAU_BGR, PUTIH_BGR = (80, 170, 60), (255, 255, 255)
LEBAR, TINGGI = 800, 520
YAKIN_MIN = 0.6


def kotak_panduan(frame):
    """Persegi di tengah frame tempat mangga diletakkan."""
    h, w = frame.shape[:2]
    s = int(min(h, w) * 0.88)
    return (w - s) // 2, (h - s) // 2, s


class Aplikasi(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Klasifikasi Jenis Mangga - KNN")
        self.configure(bg=LATAR)
        self.minsize(1080, 640)

        self.kamera = None
        self.gambar = None       # gambar diam yang sedang ditampilkan
        self.kotak = None        # kotak mangga (x, y, w, h) pada tampilan
        self.terakhir = None     # (vektor, crop) untuk disimpan sebagai sampel
        self.sibuk = False
        self.sesi = 0            # hasil dari sesi lama diabaikan
        self.antrean = queue.Queue()

        self.X0, self.y0 = muat_dataset()
        self.v_k = tk.IntVar(value=5)
        self.v_metrik = tk.StringVar(value=METRIK[0])
        self.v_indeks = tk.IntVar(value=0)
        self.v_langsung = tk.BooleanVar(value=False)
        self.v_label = tk.StringVar(value=JENIS[0])
        self._gaya()
        self._susun()
        self.latih()

        self.bind("<space>", self._spasi)
        self.protocol("WM_DELETE_WINDOW", self.keluar)
        self._detak()
        self._detak_langsung()

    # ---------- tampilan ----------
    def _gaya(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=TEKS, font=("Segoe UI", 10))
        s.configure("TButton", padding=(12, 7), background="#e8e6dc", borderwidth=0)
        s.map("TButton", background=[("disabled", "#efeee9"), ("active", "#dcd9cb")],
              foreground=[("disabled", "#9a9f94")])
        s.configure("Utama.TButton", background=AKSEN, foreground="#ffffff")
        s.map("Utama.TButton", background=[("active", "#24552d")], foreground=[("active", "#ffffff")])
        s.configure("Bar.TCheckbutton", background=LATAR)
        s.configure("Horizontal.TProgressbar", background=AKSEN, troughcolor="#ebe9e0", borderwidth=0)
        s.configure("Redup.TLabel", foreground=REDUP)
        s.configure("Judul.TLabel", font=("Segoe UI Semibold", 11))

    def _susun(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        kiri = tk.Frame(self, bg=LATAR)
        kiri.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=16)
        kiri.rowconfigure(0, weight=1)
        kiri.columnconfigure(0, weight=1)
        self.kanvas = tk.Canvas(kiri, width=LEBAR, height=TINGGI, bg="#1d211b", highlightthickness=0)
        self.kanvas.grid(row=0, column=0, sticky="nsew")

        bar = tk.Frame(kiri, bg=LATAR)
        bar.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.b_kamera = ttk.Button(bar, text="Buka kamera", command=self.alih_kamera)
        self.b_kamera.pack(side="left")
        ttk.Button(bar, text="Klasifikasi (spasi)", style="Utama.TButton",
                   command=self.klasifikasi).pack(side="left", padx=8)
        ttk.Button(bar, text="Buka gambar...", command=self.buka_gambar).pack(side="left")
        ttk.Checkbutton(bar, text="Langsung", variable=self.v_langsung,
                        style="Bar.TCheckbutton").pack(side="left", padx=12)
        ttk.Spinbox(bar, from_=0, to=9, width=3, textvariable=self.v_indeks,
                    state="readonly").pack(side="right")
        tk.Label(bar, text="Nomor kamera", bg=LATAR, fg=REDUP, font=("Segoe UI", 10)).pack(side="right", padx=6)

        p = tk.Frame(self, bg=PANEL, padx=18, pady=16)
        p.grid(row=0, column=1, sticky="ns", padx=(8, 16), pady=16)
        self.l_hasil = tk.Label(p, text="-", bg=PANEL, fg=TEKS, font=("Segoe UI Semibold", 26), anchor="w")
        self.l_hasil.pack(fill="x")
        self.l_status = tk.Label(p, bg=PANEL, fg=REDUP, font=("Segoe UI", 10), anchor="nw",
                                 justify="left", wraplength=300, height=3)
        self.l_status.pack(fill="x", pady=(0, 6))

        t = ttk.Frame(p)
        t.pack(fill="x")
        t.columnconfigure(1, weight=1)
        self.batang = {}
        for i, j in enumerate(JENIS):
            ttk.Label(t, text=j, width=9).grid(row=i, column=0, sticky="w", pady=2)
            b = ttk.Progressbar(t, maximum=1, length=170)
            b.grid(row=i, column=1, sticky="ew")
            n = ttk.Label(t, text="0%", width=5, anchor="e")
            n.grid(row=i, column=2)
            self.batang[j] = (b, n)

        ttk.Label(p, text="Tetangga terdekat", style="Judul.TLabel").pack(anchor="w", pady=(12, 2))
        self.l_tetangga = tk.Label(p, bg=PANEL, fg=REDUP, font=("Segoe UI", 10), justify="left",
                                   anchor="nw", wraplength=300, height=2)
        self.l_tetangga.pack(anchor="w", fill="x")

        ttk.Label(p, text="Pengaturan KNN", style="Judul.TLabel").pack(anchor="w", pady=(12, 4))
        q = ttk.Frame(p)
        q.pack(fill="x")
        ttk.Label(q, text="K").pack(side="left")
        ttk.Spinbox(q, from_=1, to=25, increment=2, width=4, textvariable=self.v_k, state="readonly",
                    command=self.latih).pack(side="left", padx=(6, 12))
        c = ttk.Combobox(q, values=METRIK, width=11, textvariable=self.v_metrik, state="readonly")
        c.pack(side="left")
        c.bind("<<ComboboxSelected>>", lambda e: self.latih())
        self.b_evaluasi = ttk.Button(q, text="Evaluasi", command=self.buka_evaluasi)
        self.b_evaluasi.pack(side="right", padx=(12, 0))

        ttk.Label(p, text="Tambah data latih", style="Judul.TLabel").pack(anchor="w", pady=(12, 4))
        r = ttk.Frame(p)
        r.pack(fill="x")
        ttk.Combobox(r, values=JENIS, width=12, textvariable=self.v_label, state="readonly").pack(side="left")
        self.b_simpan = ttk.Button(r, text="Simpan sampel", command=self.simpan_sampel, state="disabled")
        self.b_simpan.pack(side="right")
        self.l_data = ttk.Label(p, style="Redup.TLabel", wraplength=300)
        self.l_data.pack(anchor="w", pady=(6, 0))

    def status(self, teks, warna=REDUP):
        self.l_status.config(text=teks, fg=warna)

    def kosongkan_hasil(self):
        self.sesi += 1
        self.kotak = self.terakhir = None
        self.b_simpan.config(state="disabled")
        self.l_hasil.config(text="-")
        self.l_tetangga.config(text="")
        for b, n in self.batang.values():
            b["value"] = 0
            n.config(text="0%")

    def gambar_layar(self, img):
        W, H = max(self.kanvas.winfo_width(), 2), max(self.kanvas.winfo_height(), 2)
        self.kanvas.delete("all")
        if img is None:
            pesan = "Membuka kamera..." if self.kamera else "Buka kamera atau pilih gambar mangga"
            self.kanvas.create_text(W // 2, H // 2, text=pesan, fill="#c9cfc3", font=("Segoe UI", 13))
            return
        h, w = img.shape[:2]
        s = min(W / w, H / h)
        lihat = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)

        def persegi(x, y, a, b, warna, tebal):
            cv2.rectangle(lihat, (int(x * s), int(y * s)), (int((x + a) * s), int((y + b) * s)), warna, tebal)

        if self.kamera:
            x, y, sisi = kotak_panduan(img)
            persegi(x, y, sisi, sisi, (0, 0, 0), 3)  # garis luar agar terlihat di latar putih
            persegi(x, y, sisi, sisi, PUTIH_BGR, 1)
        if self.kotak:
            persegi(*self.kotak, HIJAU_BGR, 3)
        self.foto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(lihat, cv2.COLOR_BGR2RGB)))
        self.kanvas.create_image(W // 2, H // 2, image=self.foto)

    # ---------- kamera dan gambar ----------
    def alih_kamera(self):
        if self.kamera:
            self.tutup_kamera()
            self.kosongkan_hasil()
            self.status("Kamera ditutup.")
            return
        self.gambar = None
        self.kosongkan_hasil()
        self.kamera = Kamera(self.v_indeks.get())
        self.b_kamera.config(text="Tutup kamera")
        self.status("Letakkan satu mangga di dalam kotak, di atas kertas putih polos.")

    def tutup_kamera(self):
        if self.kamera:
            self.kamera.tutup()
            self.kamera = None
        self.b_kamera.config(text="Buka kamera")

    def buka_gambar(self):
        path = filedialog.askopenfilename(
            title="Pilih gambar mangga",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua file", "*.*")])
        if not path:
            return
        try:
            img = baca_gambar(path)
        except ValueError as e:
            messagebox.showerror("Gagal membuka gambar", str(e))
            return
        self.tutup_kamera()
        self.kosongkan_hasil()
        self.gambar = img
        self.klasifikasi()

    # ---------- klasifikasi ----------
    def _spasi(self, event):
        # Tombol dan kotak centang yang terfokus sudah menangani spasi sendiri.
        if not isinstance(event.widget, (ttk.Button, ttk.Checkbutton)):
            self.klasifikasi()

    def klasifikasi(self):
        img = self.kamera.frame if self.kamera else self.gambar
        if img is None:
            self.status("Buka kamera atau gambar terlebih dahulu.", PERINGATAN)
            return
        if self.sibuk:
            return
        x = y = 0
        if self.kamera:
            x, y, s = kotak_panduan(img)
            img = img[y:y + s, x:x + s]
        self.sibuk = True
        threading.Thread(target=self._kerja, args=(self.sesi, img.copy(), x, y), daemon=True).start()

    def _kerja(self, sesi, img, dx, dy):
        try:
            vektor, (x, y, w, h) = ekstrak(img)
            isi = (vektor, img[y:y + h, x:x + w], (x + dx, y + dy, w, h))
        except Exception as e:  # diteruskan ke antarmuka
            isi = e
        self.antrean.put(("hasil", sesi, isi))

    def tampilkan(self, isi):
        if isinstance(isi, Exception):
            self.kosongkan_hasil()
            dikenal = isinstance(isi, ManggaTidakDitemukan)
            self.status(str(isi) if dikenal else f"Terjadi kesalahan: {isi}", PERINGATAN)
            return
        vektor, crop, self.kotak = isi
        self.terakhir = (vektor, crop)
        self.b_simpan.config(state="normal")
        self.tampilkan_prediksi()

    def tampilkan_prediksi(self):
        h = self.model.prediksi(self.terakhir[0])
        for j, (b, n) in self.batang.items():
            v = h.suara.get(j, 0)
            b["value"] = v
            n.config(text=f"{v:.0%}")
        self.l_tetangga.config(text=", ".join(f"{l} ({d:.2f})" for l, d in h.tetangga[:5]))
        if h.asing:
            self.l_hasil.config(text="Tidak dikenali")
            self.status(f"Jauh dari semua data latih. Yang paling mirip: {h.label}.", PERINGATAN)
        else:
            self.l_hasil.config(text=h.label)
            if h.keyakinan < YAKIN_MIN:
                self.status(f"Kurang yakin, hanya {h.keyakinan:.0%} suara tetangga. Coba ulangi.", PERINGATAN)
            else:
                self.status(f"{h.keyakinan:.0%} suara tetangga terdekat.")

    # ---------- data latih dan evaluasi ----------
    def latih(self):
        Xs, ys = muat_sampel()
        self.X = np.vstack([self.X0, Xs])
        self.y = np.concatenate([self.y0, ys])
        self.model = KNN(self.v_k.get(), self.v_metrik.get()).latih(self.X, self.y)
        self.l_data.config(text=f"{len(self.y0)} data asli + {len(ys)} sampel tambahan")
        if self.terakhir:
            self.tampilkan_prediksi()

    def simpan_sampel(self):
        if not self.terakhir:
            return
        vektor, crop = self.terakhir
        label = self.v_label.get()
        try:
            tambah_sampel(vektor, label, crop)
        except (OSError, ValueError) as e:
            messagebox.showerror("Gagal menyimpan", str(e))
            return
        self.kosongkan_hasil()  # cegah sampel yang sama tersimpan dua kali
        self.latih()
        self.status(f"Sampel {label} disimpan dan langsung dipakai.")

    def buka_evaluasi(self):
        self.b_evaluasi.config(state="disabled")
        arg = (self.X, self.y, self.v_k.get(), self.v_metrik.get())

        def kerja():
            try:
                isi = arg[2:] + evaluasi(*arg)
            except Exception as e:  # diteruskan ke antarmuka
                isi = e
            self.antrean.put(("evaluasi", None, isi))
        threading.Thread(target=kerja, daemon=True).start()

    def tampilkan_evaluasi(self, isi):
        self.b_evaluasi.config(state="normal")
        if isinstance(isi, Exception):
            messagebox.showerror("Evaluasi gagal", str(isi))
            return
        k, metrik, akurasi, kelas, cm = isi
        w = tk.Toplevel(self, bg=PANEL, padx=20, pady=16)
        w.title("Evaluasi KNN")
        w.transient(self)
        ttk.Label(w, text=f"Akurasi {akurasi:.1%}", font=("Segoe UI Semibold", 20)).pack(anchor="w")
        ttk.Label(w, text=f"5-fold cross-validation, K={k}, {metrik}, {cm.sum()} data",
                  style="Redup.TLabel").pack(anchor="w", pady=(0, 12))
        t = ttk.Frame(w)
        t.pack()
        for i, teks in enumerate(["Asli \\ Prediksi"] + kelas + ["Presisi", "Recall"]):
            ttk.Label(t, text=teks, style="Redup.TLabel").grid(row=0, column=i, padx=6, pady=4)
        for i, c in enumerate(kelas):
            ttk.Label(t, text=c).grid(row=i + 1, column=0, sticky="w", padx=6)
            for j in range(len(kelas)):
                a = cm[i, j] / max(cm[i].sum(), 1)
                warna = "#%02x%02x%02x" % tuple(int(255 + (z - 255) * a) for z in (47, 107, 58))
                tk.Label(t, text=cm[i, j], width=7, pady=6, bg=warna, font=("Segoe UI", 10),
                         fg="#ffffff" if a > 0.5 else TEKS).grid(row=i + 1, column=j + 1, padx=1, pady=1)
            presisi, recall = cm[i, i] / max(cm[:, i].sum(), 1), cm[i, i] / max(cm[i].sum(), 1)
            ttk.Label(t, text=f"{presisi:.0%}").grid(row=i + 1, column=len(kelas) + 1)
            ttk.Label(t, text=f"{recall:.0%}").grid(row=i + 1, column=len(kelas) + 2)
        self.jendela_evaluasi = w

    # ---------- putaran utama ----------
    def _detak(self):
        while not self.antrean.empty():
            jenis, sesi, isi = self.antrean.get()
            if jenis == "evaluasi":
                self.tampilkan_evaluasi(isi)
            else:
                self.sibuk = False
                if sesi == self.sesi:
                    self.tampilkan(isi)
        if self.kamera and self.kamera.galat:
            pesan = self.kamera.galat
            self.tutup_kamera()
            self.kosongkan_hasil()
            self.status(pesan + " Coba nomor kamera lain.", PERINGATAN)
        self.gambar_layar(self.kamera.frame if self.kamera else self.gambar)
        self.after(33, self._detak)

    def _detak_langsung(self):
        if self.v_langsung.get() and self.kamera and self.kamera.frame is not None:
            self.klasifikasi()
        self.after(500, self._detak_langsung)

    def keluar(self):
        self.tutup_kamera()
        self.destroy()


if __name__ == "__main__":
    Aplikasi().mainloop()
