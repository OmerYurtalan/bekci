"""Kavga / itiş kakış olasılığı.

Kişinin kim olduğuna bakılmaz. Birbirine yakın duranların hareketinden altı sayı çıkarılır,
lojistik regresyon bunlardan 0-1 arası bir olasılık üretir.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .turler import Kare, Kutu

Dizi = NDArray[np.float64]

AGIRLIK = Path(__file__).with_name("kavga_agirlik.json")
SESSIZLIK = 0.1  # saniyede bu kadar "insan boyu"ndan az hareket düzensizlik üretmez
OZELLIKLER = ("enerji", "enerji_tepe", "duzensizlik", "ortusme", "grup_orani", "grup_boyu")


def gruplar(kutular: list[Kutu]) -> list[list[int]]:
    """Aralarındaki yatay boşluk çeyrek boydan az, ayakları benzer hizada olanları grupla."""
    ust = list(range(len(kutular)))

    def kok(i: int) -> int:
        while ust[i] != i:
            i = ust[i]
        return i

    for i, (x1, y1, w1, b1) in enumerate(kutular):
        for j in range(i + 1, len(kutular)):
            x2, y2, w2, b2 = kutular[j]
            boy = (b1 + b2) / 2
            bosluk = max(x1, x2) - min(x1 + w1, x2 + w2)
            if bosluk < 0.25 * boy and abs((y1 + b1) - (y2 + b2)) < 0.5 * boy:
                ust[kok(i)] = kok(j)
    g: dict[int, list[int]] = {}
    for i in range(len(kutular)):
        g.setdefault(kok(i), []).append(i)
    return [v for v in g.values() if len(v) >= 2]


def cevrele(kutular: list[Kutu]) -> Kutu:
    """Bütün kutuları içine alan en küçük kutu."""
    x0, y0 = min(k[0] for k in kutular), min(k[1] for k in kutular)
    return x0, y0, max(k[0] + k[2] for k in kutular) - x0, max(k[1] + k[3] for k in kutular) - y0


def ortusme(kutular: list[Kutu]) -> float:
    en = 0.0
    for i, (x1, y1, w1, b1) in enumerate(kutular):
        for x2, y2, w2, b2 in kutular[i + 1 :]:
            yatay = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            dikey = max(0, min(y1 + b1, y2 + b2) - max(y1, y2))
            en = max(en, yatay * dikey / max(1, min(w1 * b1, w2 * b2)))
    return en


@dataclass(frozen=True)
class _Olcum:
    enerji: float
    duzensizlik: float
    ortusme: float
    kisi: int
    bolge: Kutu


class KavgaTespiti:
    def __init__(self, saniye: float = 2.0, genislik: int = 480, agirlik: Path = AGIRLIK) -> None:
        self.saniye, self.genislik = saniye, genislik
        m = json.loads(agirlik.read_text(encoding="utf-8"))
        self._w, self._ort, self._std = (np.array(m[k], dtype=np.float64) for k in ("w", "ort", "std"))
        if not len(self._w) == len(self._ort) == len(self._std) == len(OZELLIKLER):
            raise ValueError("Ağırlık dosyası özelliklerle uyuşmuyor")
        self._sabit = float(m["sabit"])
        self._onceki: tuple[Kare, float] | None = None
        self._gecmis: deque[tuple[float, _Olcum | None]] = deque()

    def guncelle(self, kare: Kare, kutular: list[Kutu], an: float) -> tuple[float, Kutu | None]:
        """`an` saniye cinsinden kare zamanı. (olasılık, bölge) döndürür."""
        olcek = self.genislik / kare.shape[1]
        kucuk = cv2.resize(kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        gri = np.asarray(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        if self._onceki is not None and self._onceki[0].shape == gri.shape and an > self._onceki[1]:
            ham = cv2.calcOpticalFlowFarneback(  # type: ignore[call-overload,unused-ignore]
                self._onceki[0], gri, None, 0.5, 3, 15, 2, 5, 1.1, 0
            )
            akis: Dizi = np.asarray(ham, dtype=np.float64)
            akis = akis - np.median(akis.reshape(-1, 2), axis=0)  # kamera titremesini çıkar
            self._gecmis.append((an, self._olc(akis / (an - self._onceki[1]), kutular, olcek)))
        self._onceki = (gri, an)
        while self._gecmis and an - self._gecmis[0][0] > self.saniye:
            self._gecmis.popleft()
        oz = self.ozellikler()
        if oz is None or an - self._gecmis[0][0] < 0.6 * self.saniye:
            return 0.0, None
        z = self._sabit + float(self._w @ ((oz - self._ort) / self._std))
        bolge = next(o.bolge for _, o in reversed(self._gecmis) if o is not None)
        return float(1 / (1 + np.exp(-z))), bolge

    @staticmethod
    def _olc(akis: Dizi, kutular: list[Kutu], olcek: float) -> _Olcum | None:
        """En hareketli grubu ölç.

        Her kişinin kendi hızı çıkarılır: yürüyenin gövdesi birlikte hareket eder ve geriye az şey
        kalır, itişenin kolu, bacağı ve gövdesi ayrı ayrı hareket eder.
        """
        en: _Olcum | None = None
        for g in gruplar(kutular):
            secili = [kutular[i] for i in g]
            enerji, duzensiz = [], []
            for x, y, w, b in secili:
                y0, x0 = max(0, int(y * olcek)), max(0, int(x * olcek))
                v = akis[y0 : int((y + b) * olcek), x0 : int((x + w) * olcek)].reshape(-1, 2)
                if len(v) < 20:
                    continue
                hiz = np.hypot(v[:, 0], v[:, 1])
                v = v[hiz >= np.quantile(hiz, 0.6)]  # arka planı değil, hareket eden pikselleri al
                kalan = v - np.median(v, axis=0)
                enerji.append(float(np.hypot(kalan[:, 0], kalan[:, 1]).mean() / (b * olcek)))
                toplam = v.sum(axis=0)
                yol = np.hypot(v[:, 0], v[:, 1]).sum()
                # Payda tabanı: kıpırdamayan kişide kamera gürültüsü "düzensizlik" sayılmasın
                duzensiz.append(float((yol - np.hypot(toplam[0], toplam[1])) / (yol + SESSIZLIK * b * olcek * len(v))))
            if not enerji:
                continue
            e = float(np.mean(sorted(enerji)[-2:]))  # en hareketli iki kişi, saniyede kaç "insan boyu"
            if en is None or e > en.enerji:
                en = _Olcum(e, float(np.mean(duzensiz)), ortusme(secili), len(g), cevrele(secili))
        return en

    def ozellikler(self) -> Dizi | None:
        """Son `saniye` içindeki ölçümlerin özeti, sıra OZELLIKLER ile aynı."""
        olculen = [o for _, o in self._gecmis if o is not None]
        if not olculen:
            return None
        e = np.array([o.enerji for o in olculen])
        return np.array([
            np.log1p(e.mean()),
            np.log1p(np.quantile(e, 0.9)),
            np.mean([o.duzensizlik for o in olculen]),
            np.mean([o.ortusme for o in olculen]),
            len(olculen) / len(self._gecmis),
            min(np.mean([o.kisi for o in olculen]), 6),
        ])
