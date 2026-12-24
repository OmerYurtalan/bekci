"""Bir kareyi alıp olaylara çeviren boru hattı. Kamera, ekran ve diskten habersizdir."""
from __future__ import annotations

from dataclasses import dataclass, field

from .ayarlar import Ayarlar
from .kavga import KavgaTespiti, cevrele, gruplar
from .kurallar import NesneKurali, SureKurali
from .takipci import Hedef, Takipci
from .turler import Kare, Kutu, Olay, Tespit, Tespitci


@dataclass(frozen=True)
class Sonuc:
    tespit: Tespit
    hedefler: list[Hedef]
    tehlikeli: dict[int, str]  # kişi numarası -> elindeki nesne
    kavga: float
    kavga_yeri: Kutu | None
    olaylar: list[Olay] = field(default_factory=list)


class Bekci:
    def __init__(self, ayar: Ayarlar, tespitci: Tespitci, kavga: KavgaTespiti | None = None) -> None:
        self.ayar = ayar
        self.tespitci = tespitci
        self.takipci = Takipci()
        self.kavga = kavga or KavgaTespiti()
        self.nesne_kurali = NesneKurali()
        self.kavga_kurali = SureKurali(ayar.kavga_sure, ayar.kavga_bekle, ayar.kavga_bosluk)
        self.kalabalik_kurali = SureKurali(ayar.kalabalik_sure, ayar.kalabalik_bekle, bosluk=1.0)
        self._kavga_an: float | None = None
        self._kavga_sonuc: tuple[float, Kutu | None] = (0.0, None)

    def isle(self, kare: Kare, an: float) -> Sonuc:
        t = self.tespitci.bul(kare)
        hedefler = self.takipci.guncelle(t.kisiler)
        olaylar = [
            Olay(f"Tehlikeli nesne: {ad}", f"{h.no} numaralı kişinin elinde {ad} görüldü.", h.kutu)
            for h, ad in self.nesne_kurali.guncelle(hedefler, t.nesneler)
        ]
        olaylar += self._kavga(kare, t.kisiler, an) + self._kalabalik(t.kisiler, an)
        return Sonuc(t, hedefler, dict(self.nesne_kurali.aktif), *self._kavga_sonuc, olaylar)

    def _kavga(self, kare: Kare, kisiler: list[Kutu], an: float) -> list[Olay]:
        if self._kavga_an is None or an - self._kavga_an >= self.ayar.kavga_aralik:
            self._kavga_an = an
            self._kavga_sonuc = self.kavga.guncelle(kare, kisiler, an)
        olasilik, yer = self._kavga_sonuc
        if self.kavga_kurali.guncelle(olasilik > self.ayar.kavga_esik, an) and yer:
            return [Olay("Kavga olabilir", f"Olasılık %{olasilik * 100:.0f}.", yer)]
        return []

    def _kalabalik(self, kisiler: list[Kutu], an: float) -> list[Olay]:
        en_buyuk = max(gruplar(kisiler), key=len, default=[])
        if self.kalabalik_kurali.guncelle(len(en_buyuk) >= self.ayar.kalabalik, an):
            yer = cevrele([kisiler[i] for i in en_buyuk])
            return [Olay("Yoğun kalabalık", f"Bir arada {len(en_buyuk)} kişi.", yer, ilgililer_acik=False)]
        return []
