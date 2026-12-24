"""Kamera, video dosyası ya da ağ yayını okur. Canlı kaynak koparsa yeniden bağlanır."""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2

from .ayarlar import AyarHatasi
from .turler import Kare

log = logging.getLogger(__name__)
AG = ("rtsp://", "rtsps://", "https://")


def maskele(kaynak: str) -> str:
    """Kamera adresindeki kullanıcı adı ve parolayı kayda yazma."""
    return re.sub(r"(?<=://)[^/@]*@", "***@", kaynak)


def dogrula(kaynak: str) -> int | str:
    if re.fullmatch(r"\d{1,2}", kaynak):
        return int(kaynak)
    if kaynak.lower().startswith(AG):
        return kaynak
    if "://" in kaynak:
        raise AyarHatasi(f"Desteklenmeyen adres: {maskele(kaynak)}")
    if not Path(kaynak).is_file():
        raise AyarHatasi(f"Dosya bulunamadı: {kaynak}")
    return kaynak


class Kaynak:
    def __init__(self, kaynak: str, deneme: int = 5, ac: Callable[[Any], Any] = cv2.VideoCapture,
                 uyu: Callable[[float], None] = time.sleep) -> None:
        self._hedef = dogrula(kaynak)
        self.canli = not isinstance(self._hedef, str) or self._hedef.lower().startswith(AG)
        self._ad, self._deneme, self._ac, self._uyu = maskele(kaynak), deneme, ac, uyu
        self._yakala = ac(self._hedef)
        if not self._yakala.isOpened():
            raise AyarHatasi(f"Kaynak açılamadı: {self._ad}")
        fps = self._yakala.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 25.0

    def kareler(self) -> Iterator[tuple[float, Kare]]:
        """(saniye, kare) üretir. Dosyada video zamanı, canlıda gerçek zaman kullanılır."""
        basla, n, hata = time.perf_counter(), 0, 0
        try:
            while True:
                ok, kare = self._yakala.read()
                if ok:
                    hata = 0
                    yield (time.perf_counter() - basla if self.canli else n / self.fps), kare
                    n += 1
                elif not self.canli or hata >= self._deneme:
                    return
                else:
                    hata += 1
                    log.warning("Görüntü kesildi (%s), yeniden bağlanılıyor %d/%d", self._ad, hata, self._deneme)
                    self._yakala.release()
                    self._uyu(min(2**hata, 30))
                    self._yakala = self._ac(self._hedef)
        finally:
            self._yakala.release()
