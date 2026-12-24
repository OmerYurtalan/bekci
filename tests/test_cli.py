import cv2
import pytest

from bekci import cli
from bekci.ayarlar import Ayarlar


@pytest.fixture
def video(tmp_path, kare):
    yol = tmp_path / "giris.mp4"
    y = cv2.VideoWriter(str(yol), cv2.VideoWriter.fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(25):
        y.write(kare)
    y.release()
    return yol


def test_uctan_uca(video, tmp_path, silahli, monkeypatch, capsys):
    monkeypatch.setattr(cli, "hazir_model", lambda _: tmp_path / "m.pt")
    monkeypatch.setattr(cli, "YoloTespitci", lambda *_: silahli)
    klasor, cikti = tmp_path / "alarmlar", tmp_path / "sonuc.mp4"
    assert cli.main([str(video), "--ekransiz", "--klasor", str(klasor), "-o", str(cikti)]) == 0
    assert "bıçak" in (klasor / "index.html").read_text(encoding="utf-8")
    assert len(list(klasor.glob("*.jpg"))) == 2
    assert cikti.stat().st_size > 0


def test_silah_modeli_ozetsiz_kabul_edilmez():
    with pytest.raises(SystemExit):
        cli.main(["0", "--silah-modeli", "x.pt"])


@pytest.mark.parametrize("arg", [["olmayan.mp4", "--ekransiz"], ["0", "--kavga-esik", "7"],
                                 ["0", "--silah-modeli", "yok.pt", "--silah-sha256", "0"]])
def test_hatali_giris_iz_dokmeden_biter(arg, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "hazir_model", lambda _: tmp_path / "m.pt")
    monkeypatch.setattr(cli, "YoloTespitci", lambda *_: None)
    assert cli.main(arg) == 2


def test_q_tusu_ve_ctrl_c(video, tmp_path, silahli, monkeypatch):
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: ord("q"))
    a = cli.secenekler().parse_args([str(video), "--sessiz"])
    assert cli.calistir(a, Ayarlar(klasor=tmp_path / "a"), silahli) == 0

    def dur(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cv2, "waitKey", dur)
    assert cli.calistir(a, Ayarlar(klasor=tmp_path / "b"), silahli) == 0
