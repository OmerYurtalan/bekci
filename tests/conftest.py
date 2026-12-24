import numpy as np
import pytest

from bekci.turler import Nesne, Tespit


class SahteTespitci:
    """Önceden yazılmış tespitleri sırayla verir, bitince sonuncuyu tekrarlar."""

    def __init__(self, *tespitler):
        self.tespitler, self.i = tespitler, -1

    def bul(self, kare):
        self.i = min(self.i + 1, len(self.tespitler) - 1)
        return self.tespitler[self.i]


SOL, SAG = (100, 60, 60, 160), (400, 60, 60, 160)
BICAK_SOLDA = Nesne("bıçak", 0.8, (150, 130, 20, 30))


@pytest.fixture
def kare():
    return np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)


@pytest.fixture
def silahli():
    return SahteTespitci(Tespit([SOL, SAG], [BICAK_SOLDA]))
