import csv
import os
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest
from conftest import SAG, SOL

from bekci.defter import OlayDefteri
from bekci.gorsel import ilgisizleri_gizle, kose_penceresi, yakinlastir
from bekci.turler import Olay

OLAY = Olay("Kavga", "deneme", SOL)


def test_kayit_ve_yeniden_acilis(tmp_path, kare):
    yakin = OlayDefteri(tmp_path).ekle(OLAY, kare, [SOL, SAG])
    assert yakin.shape[0] == 480  # yakınlaştırıldı
    assert len(list(tmp_path.glob("*.jpg"))) == 2
    assert [s["tur"] for s in OlayDefteri(tmp_path).satirlar] == ["Kavga"]


def test_sayfada_html_calismaz(tmp_path, kare):
    OlayDefteri(tmp_path).ekle(Olay("<script>alert(1)</script>", '"><img>', SOL), kare, [])
    metin = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<script>" not in metin
    assert "Content-Security-Policy" in metin


def test_suresi_dolan_kayit_fotografiyla_silinir(tmp_path, kare):
    d = OlayDefteri(tmp_path)
    d.ekle(OLAY, kare, [])
    d.satirlar[0]["zaman"] = (datetime.now() - timedelta(days=40)).isoformat(timespec="seconds")
    d._yaz()
    assert OlayDefteri(tmp_path, sakla_gun=30).satirlar == []
    assert not list(tmp_path.glob("*.jpg"))


def test_kayit_siniri_diski_korur(tmp_path, kare):
    d = OlayDefteri(tmp_path, en_cok_kayit=3)
    for _ in range(6):
        d.ekle(OLAY, kare, [])
    assert len(d.satirlar) == 3
    assert len(list(tmp_path.glob("*.jpg"))) == 6


def test_oynanmis_csv_baska_dosyayi_silemez(tmp_path):
    klasor, disarida = tmp_path / "alarmlar", tmp_path / "onemli.jpg"
    klasor.mkdir()
    disarida.write_text("x")
    with open(klasor / "alarmlar.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["zaman", "tur", "aciklama", "yakin", "sahne"],
                                 ["2001-01-01T00:00:00", "a", "b", "../onemli.jpg", "../onemli.jpg"], ["bozuk"]])
    assert OlayDefteri(klasor).satirlar == []
    assert disarida.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX izinleri")
def test_klasoru_baskalari_okuyamaz(tmp_path):
    OlayDefteri(tmp_path / "a")
    assert (tmp_path / "a").stat().st_mode & 0o077 == 0


def test_yalnizca_ilgisiz_kisinin_basi_gizlenir(kare):
    sonuc = ilgisizleri_gizle(kare, [SOL, SAG], OLAY)
    bas = lambda g, k: g[k[1] : k[1] + 30, k[0] : k[0] + k[2]]  # noqa: E731
    assert np.array_equal(bas(sonuc, SOL), bas(kare, SOL))
    assert not np.array_equal(bas(sonuc, SAG), bas(kare, SAG))
    herkes = ilgisizleri_gizle(kare, [SOL, SAG], Olay("Kalabalık", "", SOL, ilgililer_acik=False))
    assert not np.array_equal(bas(herkes, SOL), bas(kare, SOL))


def test_fotograf_yazilamazsa_gunluge_duser(tmp_path, kare, monkeypatch, caplog):
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    OlayDefteri(tmp_path).ekle(OLAY, kare, [])
    assert "yazılamadı" in caplog.text


@pytest.mark.parametrize("kutu", [(-50, -50, 100, 100), (630, 350, 60, 90), (900, 900, 10, 10), (0, 0, 0, 0)])
def test_kenardaki_kutular_cokertmez(kare, kutu):
    y = yakinlastir(kare, kutu)
    assert min(y.shape[:2]) > 0
    ilgisizleri_gizle(kare, [kutu], OLAY)
    kose_penceresi(kare, y)
