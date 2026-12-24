"""Komut satırı: kaynağı, boru hattını, ekranı ve defteri birbirine bağlar."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import cv2

from . import gorsel
from .ayarlar import AyarHatasi, Ayarlar
from .boru import Bekci, Sonuc
from .defter import OlayDefteri
from .kaynak import Kaynak
from .kaynak import dogrula as kaynak_dogrula
from .model import ModelHatasi, YoloTespitci, dogrula, hazir_model
from .turler import Kare, Tespitci

log = logging.getLogger("bekci")


def secenekler() -> argparse.ArgumentParser:
    v = Ayarlar()
    p = argparse.ArgumentParser("bekci", description="Sorun görünce görevliyi çağıran güvenlik kamerası asistanı")
    p.add_argument("kaynak", nargs="?", default=os.environ.get("BEKCI_KAYNAK", "0"),
                   help="kamera numarası, video dosyası ya da rtsp adresi (parolalı adresi BEKCI_KAYNAK ile ver)")
    p.add_argument("-o", "--cikti", type=Path, help="işlenmiş videoyu kaydet (bulanıklaştırılmaz)")
    p.add_argument("--kavga-esik", type=float, default=v.kavga_esik, help="düşürürsen çok yakalar ama çok yanılır")
    p.add_argument("--kalabalik", type=int, default=v.kalabalik, help="bir arada kaç kişi olunca alarm versin")
    p.add_argument("--klasor", type=Path, default=v.klasor, help="olay kayıtlarının yeri")
    p.add_argument("--sakla-gun", type=int, default=v.sakla_gun, help="kayıtlar kaç gün sonra silinsin")
    p.add_argument("--bulaniklastirma-yok", action="store_true", help="ilgisiz kişileri gizleme")
    p.add_argument("--model-klasoru", type=Path, default=Path.home() / ".cache" / "bekci")
    p.add_argument("--silah-modeli", type=Path, help="kendi eğittiğin ek model (.pt)")
    p.add_argument("--silah-sha256", help="ek modelin SHA-256 özeti, --silah-modeli ile zorunlu")
    p.add_argument("--ekransiz", action="store_true", help="pencere açma")
    p.add_argument("--sessiz", action="store_true", help="alarm sesi çalma")
    return p


def ses_cal() -> None:
    if sys.platform == "win32":
        import winsound

        winsound.MessageBeep(winsound.MB_ICONHAND)
    else:
        sys.stderr.write("\a")


def ciz(kare: Kare, s: Sonuc, kavga_esik: float) -> None:
    for h in s.hedefler:
        nesne = s.tehlikeli.get(h.no)
        if nesne:
            gorsel.cerceve(kare, h.kutu, f"{h.no} DİKKAT: {nesne}", gorsel.KIRMIZI, 3)
        else:
            gorsel.cerceve(kare, h.kutu, str(h.no), gorsel.TURUNCU if h.kayip else gorsel.YESIL, 1 if h.kayip else 2)
    for n in s.tespit.nesneler:
        gorsel.cerceve(kare, n.kutu, f"{n.ad} %{n.guven * 100:.0f}", gorsel.KIRMIZI, 1)
    if s.kavga > kavga_esik and s.kavga_yeri:
        gorsel.cerceve(kare, s.kavga_yeri, f"Kavga olabilir %{s.kavga * 100:.0f}", gorsel.KIRMIZI, 2)


def calistir(a: argparse.Namespace, ayar: Ayarlar, tespitci: Tespitci) -> int:
    """Kaynak bitene kadar çalışır, verilen alarm sayısını döndürür."""
    kaynak = Kaynak(a.kaynak)
    bekci = Bekci(ayar, tespitci)
    defter = OlayDefteri(ayar.klasor, ayar.sakla_gun, ayar.en_cok_kayit, ayar.bulaniklastir)
    yazici: cv2.VideoWriter | None = None
    son: tuple[float, Kare] | None = None
    toplam = 0
    log.info("Olay ekranı: %s", (ayar.klasor / "index.html").resolve())
    try:
        for an, kare in kaynak.kareler():
            s = bekci.isle(kare, an)
            temiz = kare.copy()
            for olay in s.olaylar:
                toplam += 1
                log.warning("ALARM %.1f sn: %s. %s", an, olay.tur, olay.aciklama)
                son = (an, defter.ekle(olay, temiz, s.tespit.kisiler))
                if not a.sessiz:
                    ses_cal()
            ciz(kare, s, ayar.kavga_esik)
            if son and an - son[0] < 6:
                gorsel.kose_penceresi(kare, son[1])
            if a.cikti:
                if yazici is None:
                    boyut = (kare.shape[1], kare.shape[0])
                    yazici = cv2.VideoWriter(str(a.cikti), cv2.VideoWriter.fourcc(*"mp4v"), kaynak.fps, boyut)
                yazici.write(kare)
            if not a.ekransiz:
                cv2.imshow("Bekci (cikis: q)", kare)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        log.info("Durduruldu")
    finally:
        if yazici is not None:
            yazici.release()
        if not a.ekransiz:
            cv2.destroyAllWindows()
    log.info("Bitti, %d alarm", toplam)
    return toplam


def main(argumanlar: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    p = secenekler()
    a = p.parse_args(argumanlar)
    if a.silah_modeli and not a.silah_sha256:
        p.error("--silah-modeli için --silah-sha256 gerekli (.pt dosyası kod çalıştırabilir)")
    try:
        ayar = Ayarlar(kavga_esik=a.kavga_esik, kalabalik=a.kalabalik, klasor=a.klasor, sakla_gun=a.sakla_gun,
                       bulaniklastir=not a.bulaniklastirma_yok)
        kaynak_dogrula(a.kaynak)  # yanlış yazılmış dosya adı için boşuna model indirme
        silah = dogrula(a.silah_modeli, a.silah_sha256) if a.silah_modeli else None
        calistir(a, ayar, YoloTespitci(ayar, hazir_model(a.model_klasoru), silah))
    except (AyarHatasi, ModelHatasi) as e:
        log.error("%s", e)
        return 2
    return 0
