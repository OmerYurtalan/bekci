"""Bütün ayarlar tek yerde. Geçersiz değer program başlarken yakalanır."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class AyarHatasi(ValueError):
    """Kullanıcının verdiği ayar kabul edilemez."""


@dataclass(frozen=True)
class Ayarlar:
    kisi_esik: float = 0.4
    nesne_esik: float = 0.35
    kavga_esik: float = 0.8
    kavga_sure: float = 2.0
    kavga_bosluk: float = 0.8  # bundan kısa kesinti süreyi sıfırlamaz
    kavga_bekle: float = 15.0
    kavga_aralik: float = 0.11  # model saniyede ~8 kareyle eğitildi
    kalabalik: int = 8
    kalabalik_sure: float = 5.0
    kalabalik_bekle: float = 60.0
    klasor: Path = Path("alarmlar")
    sakla_gun: int = 30
    en_cok_kayit: int = 2000
    bulaniklastir: bool = True

    def __post_init__(self) -> None:
        for ad in ("kisi_esik", "nesne_esik", "kavga_esik"):
            if not 0 < getattr(self, ad) < 1:
                raise AyarHatasi(f"{ad} 0 ile 1 arasında olmalı")
        for ad in ("kavga_sure", "kavga_bekle", "kalabalik_sure", "kalabalik_bekle"):
            if getattr(self, ad) <= 0:
                raise AyarHatasi(f"{ad} sıfırdan büyük olmalı")
        if self.kalabalik < 2:
            raise AyarHatasi("kalabalik en az 2 olmalı")
        if not 1 <= self.sakla_gun <= 365:
            raise AyarHatasi("sakla_gun 1 ile 365 arasında olmalı")
        if self.en_cok_kayit < 1:
            raise AyarHatasi("en_cok_kayit en az 1 olmalı")
