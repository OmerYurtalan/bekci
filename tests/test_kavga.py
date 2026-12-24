import json

import numpy as np
import pytest

from bekci.kavga import AGIRLIK, KavgaTespiti, gruplar, ortusme

IKILI = [(200, 60, 70, 200), (275, 60, 70, 200)]


def oynat(hareket, kutular=IKILI, n=30):
    """Desenli kişileri arka plan üstünde oynat, son olasılığı döndür."""
    rng = np.random.default_rng(1)
    zemin = np.full((360, 640, 3), 90, np.uint8)
    doku = [np.kron(rng.integers(0, 255, (20, 7, 3), dtype=np.uint8), np.ones((10, 10, 1), np.uint8)) for _ in kutular]
    k = KavgaTespiti()
    for i in range(n):
        kare = zemin.copy()
        for d, (x, y, w, b) in zip(doku, kutular, strict=True):
            for parca in range(4):  # gövde dört yatay dilim: kol, gövde, bacak gibi
                dx = hareket(i, parca)
                dilim = slice(y + parca * b // 4, y + (parca + 1) * b // 4)
                kare[dilim, x + dx : x + dx + w] = d[parca * b // 4 : (parca + 1) * b // 4]
        p, yer = k.guncelle(kare, kutular, i / 8)
    return p, yer


def test_yakin_duranlar_gruplanir():
    assert gruplar([(0, 0, 40, 100), (45, 0, 40, 100), (400, 0, 40, 100)]) == [[0, 1]]
    assert gruplar([(0, 0, 40, 100), (45, 300, 40, 100)]) == []  # biri çok arkada
    assert gruplar([]) == []


def test_ortusme():
    assert ortusme([(0, 0, 10, 10), (0, 0, 10, 10)]) == 1
    assert ortusme([(0, 0, 10, 10), (50, 0, 10, 10)]) == 0


def test_duzensiz_hareket_durgunluktan_yuksek_cikar():
    durgun, _ = oynat(lambda i, p: 0)
    itisme, yer = oynat(lambda i, p: int(14 * np.sin(i * 2.1 + p * 1.7)))
    assert itisme > durgun + 0.2
    assert yer == (200, 60, 145, 200)


def test_tek_kisi_kavga_sayilmaz():
    assert oynat(lambda i, p: int(14 * np.sin(i * 2.1 + p)), IKILI[:1]) == (0.0, None)


def test_cozunurluk_degisirse_cokmez():
    k = KavgaTespiti()
    k.guncelle(np.zeros((360, 640, 3), np.uint8), IKILI, 0.0)
    k.guncelle(np.zeros((480, 640, 3), np.uint8), IKILI, 0.2)


def test_bozuk_agirlik_reddedilir(tmp_path):
    m = json.loads(AGIRLIK.read_text())
    m["w"] = m["w"][:3]
    yol = tmp_path / "a.json"
    yol.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="uyuşmuyor"):
        KavgaTespiti(agirlik=yol)
