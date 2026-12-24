"""Tek karelik hataların alarma dönüşmesini engelleyen kurallar."""
from __future__ import annotations

from collections import deque

from .takipci import Hedef
from .turler import Kutu, Nesne


class SureKurali:
    """Koşul `sure` saniye sürerse bir kez True döner, sonra `bekle` saniye susar.

    `bosluk` saniyeden kısa kesintiler süreyi sıfırlamaz.
    """

    def __init__(self, sure: float, bekle: float, bosluk: float = 0.0) -> None:
        self.sure, self.bekle, self.bosluk = sure, bekle, bosluk
        self._basla: float | None = None
        self._son_dogru: float | None = None
        self._son_alarm: float | None = None

    def guncelle(self, kosul: bool, an: float) -> bool:
        if not kosul:
            if self._son_dogru is None or an - self._son_dogru > self.bosluk:
                self._basla = None
            return False
        self._son_dogru = an
        if self._basla is None:
            self._basla = an
        susuyor = self._son_alarm is not None and an - self._son_alarm < self.bekle
        if an - self._basla < self.sure or susuyor:
            return False
        self._son_alarm = an
        return True


def tasiyan(nesne: Kutu, hedefler: list[Hedef], pay: float = 0.25) -> Hedef | None:
    """Nesne kimin elinde? Kişi kutusu kol mesafesi kadar genişletilir, en çok örtüşen seçilir."""
    nx, ny, nw, nh = nesne
    en_iyi, en_oran = None, 0.3  # nesnenin en az %30'u kişinin alanında olmalı
    for h in hedefler:
        x, y, w, b = h.kutu
        ek = pay * w
        yatay = min(nx + nw, x + w + ek) - max(nx, x - ek)
        dikey = min(ny + nh, y + b) - max(ny, y - 0.1 * b)
        oran = max(0.0, yatay) * max(0.0, dikey) / max(1, nw * nh)
        if oran > en_oran:
            en_iyi, en_oran = h, oran
    return en_iyi


class NesneKurali:
    """Kişinin elinde son `pencere` karenin en az `gerekli` tanesinde nesne görülmeli."""

    def __init__(self, pencere: int = 15, gerekli: int = 6) -> None:
        self.pencere, self.gerekli = pencere, gerekli
        self._gecmis: dict[int, deque[str | None]] = {}
        self.aktif: dict[int, str] = {}

    def guncelle(self, hedefler: list[Hedef], nesneler: list[Nesne]) -> list[tuple[Hedef, str]]:
        """Bu karede yeni alarma geçen kişileri döndürür."""
        elinde: dict[int, str] = {}
        for n in nesneler:
            sahip = tasiyan(n.kutu, hedefler)
            if sahip is not None:
                elinde[sahip.no] = n.ad
        yasayan = {h.no for h in hedefler}
        self._gecmis = {no: g for no, g in self._gecmis.items() if no in yasayan}
        self.aktif = {no: ad for no, ad in self.aktif.items() if no in yasayan}
        yeni = []
        for h in hedefler:
            g = self._gecmis.setdefault(h.no, deque(maxlen=self.pencere))
            g.append(elinde.get(h.no))
            gorulen = [ad for ad in g if ad]
            if not gorulen:
                self.aktif.pop(h.no, None)  # nesneyi bıraktı, işaret kalkar
            elif len(gorulen) >= self.gerekli and h.no not in self.aktif:
                self.aktif[h.no] = max(set(gorulen), key=gorulen.count)
                yeni.append((h, self.aktif[h.no]))
        return yeni
