import numpy as np

from bekci.kalman import Kalman
from bekci.takipci import Takipci


def test_kalman_hizi_ogrenir():
    k = Kalman(0, 0)
    for t in range(1, 40):
        k.tahmin()
        k.guncelle((5 * t, 2 * t))
    assert np.allclose(k.x[2:], [5, 2], atol=0.05)


def test_olcum_yokken_belirsizlik_artar_olcumle_azalir():
    k = Kalman(0, 0)
    ilk = np.trace(k.P)
    k.tahmin()
    artmis = np.trace(k.P)
    k.guncelle((0, 0))
    assert ilk < artmis > np.trace(k.P)


def test_kovaryans_simetrik_ve_pozitif_kalir():
    k = Kalman(0, 0)
    for t in range(500):
        k.tahmin()
        if t % 3:
            k.guncelle((t, -t))
    assert np.allclose(k.P, k.P.T) and np.linalg.eigvalsh(k.P).min() > 0


def test_gizlenince_ayni_kimlik_kalir():
    t = Takipci()
    for i in range(40):
        hedef = t.guncelle([] if 18 <= i < 28 else [(i * 5, 100, 20, 40)])
    assert [h.no for h in hedef] == [1]


def test_karsilasan_iki_kisi_karismaz():
    t = Takipci()
    for i in range(60):
        hedef = t.guncelle([(i * 5, 100, 20, 40), (300 - i * 5, 100, 20, 40)])
    assert {h.no: h.kalman.x[2] > 0 for h in hedef} == {1: True, 2: False}


def test_uzun_sure_gorunmeyen_silinir():
    t = Takipci(en_cok_kayip=5)
    for _ in range(5):
        t.guncelle([(0, 0, 20, 40)])
    for _ in range(6):
        t.guncelle([])
    assert t.hedefler == []
