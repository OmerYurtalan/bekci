"""Çizim, yakınlaştırma ve bulanıklaştırma. Karar vermez, yalnızca gösterir."""
from __future__ import annotations

import cv2
import numpy as np

from .takipci import merkez
from .turler import Kare, Kutu, Olay

# OpenCV yazı tipi Türkçe harf çizemez
_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
YESIL, TURUNCU, KIRMIZI = (90, 200, 60), (0, 150, 255), (40, 40, 230)


def yaz(kare: Kare, metin: str, yer: tuple[int, int], renk: tuple[int, int, int], kalin: int = 1) -> None:
    metin = metin.translate(_ASCII)
    cv2.putText(kare, metin, yer, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), kalin + 2, cv2.LINE_AA)
    cv2.putText(kare, metin, yer, cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, kalin, cv2.LINE_AA)


def cerceve(kare: Kare, kutu: Kutu, metin: str, renk: tuple[int, int, int], kalin: int) -> None:
    x, y, w, b = kutu
    cv2.rectangle(kare, (x, y), (x + w, y + b), renk, kalin)
    yaz(kare, metin, (max(0, x), max(16, y - 6)), renk, min(kalin, 2))


def kirp(kutu: Kutu, kare: Kare) -> tuple[int, int, int, int]:
    """Kutuyu görüntü sınırlarına çek: x0, y0, x1, y1."""
    x, y, w, b = kutu
    boy, en = kare.shape[:2]
    return max(0, min(en, x)), max(0, min(boy, y)), max(0, min(en, x + w)), max(0, min(boy, y + b))


def yakinlastir(kare: Kare, kutu: Kutu, pay: float = 0.35, yukseklik: int = 480) -> Kare:
    """Kutunun çevresini biraz payla kesip büyütür."""
    x, y, w, b = kutu
    genis = (int(x - pay * w), int(y - pay * b / 2), int(w * (1 + 2 * pay)), int(b * (1 + pay)))
    x0, y0, x1, y1 = kirp(genis, kare)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return kare.copy()
    kes = kare[y0:y1, x0:x1]
    olcek = min(yukseklik / kes.shape[0], 900 / kes.shape[1])
    yontem = cv2.INTER_CUBIC if olcek > 1 else cv2.INTER_AREA
    return np.asarray(cv2.resize(kes, None, fx=olcek, fy=olcek, interpolation=yontem), dtype=np.uint8)


def ilgisizleri_gizle(kare: Kare, kisiler: list[Kutu], olay: Olay) -> Kare:
    """Olayla ilgisi olmayanların baş bölgesini mozaikler (kayıtta gereksiz kişisel veri tutmamak için)."""
    sonuc = kare.copy()
    ox, oy, ow, ob = olay.kutu
    for kutu in kisiler:
        mx, my = merkez(kutu)
        if olay.ilgililer_acik and ox <= mx <= ox + ow and oy <= my <= oy + ob:
            continue
        x, y, w, b = kutu
        x0, y0, x1, y1 = kirp((x, y - int(0.03 * b), w, max(8, int(0.25 * b))), kare)
        if x1 > x0 and y1 > y0:
            kucuk = cv2.resize(sonuc[y0:y1, x0:x1], (4, 4), interpolation=cv2.INTER_AREA)
            sonuc[y0:y1, x0:x1] = cv2.resize(kucuk, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return sonuc


def kose_penceresi(kare: Kare, yakin: Kare) -> None:
    """Son olayın yakın görüntüsünü sağ alta yerleştir."""
    boy, en = kare.shape[:2]
    o = min(0.45 * boy / yakin.shape[0], 0.4 * en / yakin.shape[1])
    k = cv2.resize(yakin, (max(1, int(yakin.shape[1] * o)), max(1, int(yakin.shape[0] * o))))
    y, x = max(0, boy - k.shape[0] - 8), max(0, en - k.shape[1] - 8)
    kare[y : y + k.shape[0], x : x + k.shape[1]] = k
    cerceve(kare, (x, y, k.shape[1], k.shape[0]), "SON ALARM", KIRMIZI, 3)
