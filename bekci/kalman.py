"""Sabit hız modelli Kalman filtresi, yalnızca NumPy ile.

Durum: [x, y, vx, vy] (piksel, piksel/kare). Ölçüm: [x, y] (kutunun merkezi).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Vektor = NDArray[np.float64]


class Kalman:
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)

    def __init__(self, x: float, y: float, ivme_gurultusu: float = 0.3, olcum_gurultusu: float = 4.0) -> None:
        self.x: Vektor = np.array([x, y, 0.0, 0.0])
        # Konumu gördük, hızı henüz bilmiyoruz: hızın belirsizliği yüksek başlar.
        self.P: Vektor = np.diag([olcum_gurultusu**2, olcum_gurultusu**2, 25.0, 25.0])
        g = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]])
        self.Q: Vektor = g @ g.T * ivme_gurultusu**2
        self.R: Vektor = np.eye(2) * olcum_gurultusu**2

    @property
    def konum(self) -> Vektor:
        return self.x[:2]

    def tahmin(self) -> None:
        """Bir kare ileri git. Ölçüm yokken de çağrılır, belirsizlik büyür."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def _fark(self, z: tuple[float, float]) -> tuple[Vektor, Vektor]:
        return np.asarray(z, dtype=np.float64) - self.H @ self.x, self.H @ self.P @ self.H.T + self.R

    def uzaklik(self, z: tuple[float, float]) -> float:
        """Mahalanobis uzaklığının karesi: belirsizlik büyükse aynı sapma daha küçük sayılır."""
        fark, s = self._fark(z)
        return float(fark @ np.linalg.solve(s, fark))

    def guncelle(self, z: tuple[float, float]) -> None:
        """Tahmini ölçümle düzelt."""
        fark, s = self._fark(z)
        kazanc = np.linalg.solve(s, self.H @ self.P).T
        self.x = self.x + kazanc @ fark
        self.P = (np.eye(4) - kazanc @ self.H) @ self.P
