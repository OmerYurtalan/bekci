import pytest
from conftest import BICAK_SOLDA, SAG, SOL

from bekci.kurallar import NesneKurali, SureKurali, tasiyan
from bekci.takipci import Takipci


@pytest.fixture
def kisiler():
    t = Takipci()
    for _ in range(3):
        h = t.guncelle([SOL, SAG])
    return h


def test_nesne_dogru_kisiye_baglanir(kisiler):
    assert tasiyan(BICAK_SOLDA.kutu, kisiler).kutu[0] == SOL[0]
    assert tasiyan((260, 130, 20, 30), kisiler) is None


def test_tek_karelik_hata_alarm_vermez(kisiler):
    k = NesneKurali()
    assert not any(k.guncelle(kisiler, [BICAK_SOLDA] if i == 5 else []) for i in range(30))


def test_israrli_tespit_bir_kez_alarm_verir(kisiler):
    k = NesneKurali()
    olay = [x for _ in range(30) for x in k.guncelle(kisiler, [BICAK_SOLDA])]
    assert [(h.kutu[0], ad) for h, ad in olay] == [(SOL[0], "bıçak")]
    assert len(k.aktif) == 1  # diğer kişi işaretlenmez


def test_nesneyi_birakinca_isaret_kalkar(kisiler):
    k = NesneKurali()
    for _ in range(10):
        k.guncelle(kisiler, [BICAK_SOLDA])
    for _ in range(15):
        k.guncelle(kisiler, [])
    assert k.aktif == {}


def test_kisi_gidince_gecmisi_silinir(kisiler):
    k = NesneKurali()
    k.guncelle(kisiler, [BICAK_SOLDA])
    k.guncelle([], [])
    assert k._gecmis == {}


@pytest.mark.parametrize(("bosluk", "beklenen"), [(0.0, 0), (0.5, 1)])
def test_kisa_kesinti_boslukla_affedilir(bosluk, beklenen):
    k = SureKurali(1.5, bekle=100, bosluk=bosluk)
    assert sum(k.guncelle(i % 10 != 9, i * 0.1) for i in range(40)) == beklenen


def test_bekleme_suresi_dolunca_yeniden_calar():
    k = SureKurali(1.0, bekle=3.0)
    assert sum(k.guncelle(True, i * 0.1) for i in range(75)) == 3
