"""Tespitleri kareler boyunca aynı kişiye bağlar."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman import Kalman
from .turler import Kutu

ESIK = 9.21  # 2 serbestlik dereceli ki-kare dağılımının %99 sınırı
IMKANSIZ = 1e6


def merkez(kutu: Kutu) -> tuple[float, float]:
    x, y, w, h = kutu
    return x + w / 2, y + h / 2


class Hedef:
    def __init__(self, no: int, kutu: Kutu) -> None:
        self.no = no
        self.kalman = Kalman(*merkez(kutu))
        self.boyut = np.array(kutu[2:], dtype=np.float64)
        self.gorulme = 1
        self.kayip = 0  # kaç karedir görünmüyor

    @property
    def kutu(self) -> Kutu:
        (x, y), (w, h) = self.kalman.konum, self.boyut
        return int(x - w / 2), int(y - h / 2), int(w), int(h)

    def gorundu(self, kutu: Kutu) -> None:
        self.kalman.guncelle(merkez(kutu))
        self.boyut = 0.8 * self.boyut + 0.2 * np.array(kutu[2:], dtype=np.float64)
        self.gorulme += 1
        self.kayip = 0


class Takipci:
    def __init__(self, en_az_gorulme: int = 3, en_cok_kayip: int = 15) -> None:
        self.en_az_gorulme = en_az_gorulme
        self.en_cok_kayip = en_cok_kayip
        self.hedefler: list[Hedef] = []
        self._sonraki = 1

    def guncelle(self, kutular: list[Kutu]) -> list[Hedef]:
        """Yeni karedeki kutuları işle, yerleşmiş hedefleri döndür."""
        for h in self.hedefler:
            h.kalman.tahmin()
        eslesen = self._eslestir(kutular)
        for i, h in enumerate(self.hedefler):
            if i in eslesen:
                h.gorundu(kutular[eslesen[i]])
            else:
                h.kayip += 1
        for j in set(range(len(kutular))) - set(eslesen.values()):
            self.hedefler.append(Hedef(self._sonraki, kutular[j]))
            self._sonraki += 1
        self.hedefler = [h for h in self.hedefler if h.kayip <= self._sabir(h)]
        return [h for h in self.hedefler if h.gorulme >= self.en_az_gorulme]

    def _sabir(self, h: Hedef) -> int:
        """Oturmuş hedef uzun, yeni hedef kısa süre beklenir."""
        return self.en_cok_kayip if h.gorulme >= self.en_az_gorulme else 2

    def _eslestir(self, kutular: list[Kutu]) -> dict[int, int]:
        """Macar algoritması: toplam uzaklığı en küçük yapan eşleşme."""
        if not self.hedefler or not kutular:
            return {}
        maliyet = np.full((len(self.hedefler), len(kutular)), IMKANSIZ)
        for i, h in enumerate(self.hedefler):
            for j, kutu in enumerate(kutular):
                d = h.kalman.uzaklik(merkez(kutu))
                if d < ESIK:
                    maliyet[i, j] = d
        satir, sutun = linear_sum_assignment(maliyet)
        return {int(i): int(j) for i, j in zip(satir, sutun, strict=True) if maliyet[i, j] < IMKANSIZ}
