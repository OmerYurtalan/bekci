"""Modüllerin paylaştığı veri tipleri."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Kare = NDArray[np.uint8]
Kutu = tuple[int, int, int, int]  # x, y, genişlik, yükseklik


@dataclass(frozen=True)
class Nesne:
    ad: str
    guven: float
    kutu: Kutu


@dataclass(frozen=True)
class Tespit:
    kisiler: list[Kutu] = field(default_factory=list)
    nesneler: list[Nesne] = field(default_factory=list)


@dataclass(frozen=True)
class Olay:
    tur: str
    aciklama: str
    kutu: Kutu
    ilgililer_acik: bool = True  # False ise kayıtta herkesin başı bulanıklaştırılır


class Tespitci(Protocol):
    """Kişi ve nesne bulan herhangi bir model. Testlerde sahtesiyle değiştirilir."""

    def bul(self, kare: Kare) -> Tespit: ...
