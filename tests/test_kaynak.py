import cv2
import numpy as np
import pytest

from bekci.ayarlar import AyarHatasi
from bekci.kaynak import Kaynak, dogrula, maskele


class SahteKamera:
    def __init__(self, okumalar, acik=True):
        self.okumalar, self.acik = okumalar, acik

    def isOpened(self):
        return self.acik

    def get(self, _):
        return 0.0

    def read(self):
        ok = self.okumalar.pop(0) if self.okumalar else False
        return ok, np.zeros((4, 4, 3), np.uint8) if ok else None

    def release(self):
        pass


def test_parola_gunluge_yazilmaz():
    assert maskele("rtsp://admin:gizli@10.0.0.5/1") == "rtsp://***@10.0.0.5/1"


@pytest.mark.parametrize("k", ["ftp://a/b", "file:///etc/passwd", "http://acik.example/v", "olmayan.mp4"])
def test_uygunsuz_kaynak_reddedilir(k):
    with pytest.raises(AyarHatasi):
        dogrula(k)


def test_hata_mesaji_parolayi_gizler():
    with pytest.raises(AyarHatasi) as e:
        Kaynak("rtsp://admin:gizli@10.0.0.5/1", ac=lambda _: SahteKamera([], acik=False))
    assert "gizli" not in str(e.value)


def test_kopan_kamera_yeniden_baglanir():
    kameralar, uyku = [SahteKamera([True]), SahteKamera([]), SahteKamera([True, True])], []
    k = Kaynak("0", deneme=3, ac=lambda _: kameralar.pop(0) if kameralar else SahteKamera([]), uyu=uyku.append)
    assert len(list(k.kareler())) == 3
    assert uyku == [2, 4, 2, 4, 8]


def test_dosyada_video_zamani_kullanilir(tmp_path):
    yol = str(tmp_path / "v.mp4")
    y = cv2.VideoWriter(yol, cv2.VideoWriter.fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(5):
        y.write(np.zeros((48, 64, 3), np.uint8))
    y.release()
    assert [round(t, 2) for t, _ in Kaynak(yol).kareler()] == [0, 0.1, 0.2, 0.3, 0.4]
