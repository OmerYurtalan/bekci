import pytest
from conftest import SahteTespitci

from bekci.ayarlar import AyarHatasi, Ayarlar
from bekci.boru import Bekci
from bekci.turler import Tespit


class SahteKavga:
    def __init__(self, olasilik):
        self.olasilik, self.cagri = olasilik, 0

    def guncelle(self, kare, kutular, an):
        self.cagri += 1
        return self.olasilik, (10, 10, 100, 100)


def olaylar(bekci, kare, saniye, fps=25):
    return [o for i in range(int(saniye * fps)) for o in bekci.isle(kare, i / fps).olaylar]


def test_silahli_kisi_olay_uretir(kare, silahli):
    o = olaylar(Bekci(Ayarlar(), silahli, SahteKavga(0)), kare, 2)
    assert [x.tur for x in o] == ["Tehlikeli nesne: bıçak"]


def test_suren_kavga_bir_kez_calar_ve_seyrek_olculur(kare):
    kavga = SahteKavga(0.95)
    o = olaylar(Bekci(Ayarlar(), SahteTespitci(Tespit()), kavga), kare, 5)
    assert [x.tur for x in o] == ["Kavga olabilir"]
    assert kavga.cagri < 50  # 125 karenin hepsinde çalışmaz


def test_dusuk_olasilik_sessiz_kalir(kare):
    assert olaylar(Bekci(Ayarlar(), SahteTespitci(Tespit()), SahteKavga(0.6)), kare, 5) == []


def test_kalabalik_alarmi_kimseyi_acik_birakmaz(kare):
    sira = Tespit([(i * 50, 100, 40, 120) for i in range(9)])
    o = olaylar(Bekci(Ayarlar(), SahteTespitci(sira), SahteKavga(0)), kare, 7)
    assert [x.tur for x in o] == ["Yoğun kalabalık"]
    assert not o[0].ilgililer_acik


@pytest.mark.parametrize("ayar", [
    {"kavga_esik": 0}, {"kisi_esik": 1.5}, {"kavga_sure": 0}, {"kalabalik": 1}, {"sakla_gun": 0}, {"sakla_gun": 9999},
    {"en_cok_kayit": 0},
])
def test_gecersiz_ayar_reddedilir(ayar):
    with pytest.raises(AyarHatasi):
        Ayarlar(**ayar)
