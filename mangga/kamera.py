"""Pembacaan kamera di thread terpisah agar antarmuka tidak macet."""
import sys
import threading
import time

import cv2


class Kamera:
    def __init__(self, indeks=0):
        self.indeks = indeks
        self.frame = None
        self.galat = None
        self._berhenti = threading.Event()
        self._thread = threading.Thread(target=self._jalan, daemon=True)
        self._thread.start()

    def _jalan(self):
        cap = None
        try:
            # DirectShow biasanya membuka kamera lebih cepat daripada MSMF di Windows.
            cap = cv2.VideoCapture(self.indeks, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
            if not cap.isOpened():
                self.galat = f"Kamera {self.indeks} tidak dapat dibuka."
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            gagal = 0
            while not self._berhenti.is_set():
                ok, frame = cap.read()
                if ok:
                    self.frame, gagal = frame, 0
                    continue
                gagal += 1
                if gagal > 50:
                    self.galat = "Kamera terputus atau sedang dipakai aplikasi lain."
                    return
                time.sleep(0.05)
        except cv2.error as e:
            self.galat = f"Kamera bermasalah: {e}"
        finally:
            if cap is not None:
                cap.release()

    def tutup(self):
        self._berhenti.set()
        self._thread.join(timeout=2)
