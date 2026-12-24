import hashlib
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bekci import model
from bekci.ayarlar import Ayarlar
from bekci.model import ModelHatasi, YoloTespitci, dogrula, hazir_model


class Dizi(list):
    tolist = list.copy


class SahteYolo:
    names = {0: "person", 1: "car", 34: "baseball bat"}  # noqa: RUF012

    def __init__(self, yol):
        self.silah = "silah" in yol

    def predict(self, kare, conf, classes, verbose):
        if self.silah:
            kutu = SimpleNamespace(cls=Dizi([1.0]), conf=Dizi([0.9]), xyxy=Dizi([[0, 0, 5, 5]]))
        else:
            assert classes == [0, 34]  # araba gibi ilgisiz sınıflar istenmez
            kutu = SimpleNamespace(cls=Dizi([0.0, 0.0, 34.0]), conf=Dizi([0.9, 0.36, 0.5]),
                                   xyxy=Dizi([[10, 20, 40, 90], [0, 0, 9, 9], [1, 2, 4, 8]]))
        return [SimpleNamespace(boxes=kutu)]


def test_yolo_ciktisi_cevrilir(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=SahteYolo))
    t = YoloTespitci(Ayarlar(), tmp_path / "m.pt", tmp_path / "silah.pt").bul(np.zeros((9, 9, 3), np.uint8))
    assert t.kisiler == [(10, 20, 30, 70)]  # düşük güvenli kişi elendi
    assert [(n.ad, n.kutu) for n in t.nesneler] == [("sopa", (1, 2, 3, 6)), ("car", (0, 0, 5, 5))]


def test_yolo_yoksa_anlasilir_hata(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(ModelHatasi, match="pip install"):
        YoloTespitci(Ayarlar(), tmp_path / "m.pt")


def test_degistirilmis_model_yuklenmez(tmp_path):
    yol = tmp_path / "m.pt"
    yol.write_bytes(b"zararli")
    with pytest.raises(ModelHatasi, match="SHA-256"):
        dogrula(yol, "0" * 64)
    assert dogrula(yol, hashlib.sha256(b"zararli").hexdigest().upper()) == yol
    with pytest.raises(ModelHatasi, match="bulunamadı"):
        dogrula(tmp_path / "yok.pt", "0" * 64)


@pytest.mark.parametrize("saglam", [True, False])
def test_indirilen_model_dogrulanir(monkeypatch, tmp_path, saglam):
    monkeypatch.setattr(model.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(b"model"))
    if saglam:
        monkeypatch.setattr(model, "MODEL_SHA256", hashlib.sha256(b"model").hexdigest())
        yol = hazir_model(tmp_path)
        assert yol.read_bytes() == b"model"
        assert hazir_model(tmp_path) == yol  # ikinci sefer indirmez, yine doğrular
    else:
        with pytest.raises(ModelHatasi):
            hazir_model(tmp_path)
        assert list(tmp_path.iterdir()) == []  # şüpheli dosya diskte kalmaz


def test_indirme_hatasi_ve_buyuk_dosya(monkeypatch, tmp_path):
    def kopuk(*_, **__):
        raise OSError("ağ yok")

    monkeypatch.setattr(model.urllib.request, "urlopen", kopuk)
    with pytest.raises(ModelHatasi, match="indirilemedi"):
        hazir_model(tmp_path)
    monkeypatch.setattr(model, "EN_BUYUK", 3)
    monkeypatch.setattr(model.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(b"cok buyuk"))
    with pytest.raises(ModelHatasi, match="büyük"):
        hazir_model(tmp_path)
