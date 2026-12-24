"""Olay kayıtları: fotoğraf, CSV ve görevlinin baktığı sayfa."""
from __future__ import annotations

import csv
import html
import logging
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from .gorsel import ilgisizleri_gizle, yakinlastir
from .turler import Kare, Kutu, Olay

log = logging.getLogger(__name__)

ALANLAR = ["zaman", "tur", "aciklama", "yakin", "sahne"]
RESIM_ADI = re.compile(r"\d{8}_\d{6}_\d{6}_(yakin|sahne)\.jpg")


def _gecerli(s: dict[str, str]) -> bool:
    """CSV dışarıdan değiştirilmiş olabilir: dosya adları yalnızca bizim ürettiğimiz biçimde kabul edilir."""
    try:
        datetime.fromisoformat(s["zaman"])
        return all(RESIM_ADI.fullmatch(s[k]) for k in ("yakin", "sahne")) and None not in s.values()
    except (KeyError, TypeError, ValueError):
        return False


class OlayDefteri:
    def __init__(self, klasor: Path, sakla_gun: int = 30, en_cok_kayit: int = 2000, bulaniklastir: bool = True) -> None:
        self.klasor = klasor
        self.sakla_gun, self.en_cok_kayit, self.bulaniklastir = sakla_gun, en_cok_kayit, bulaniklastir
        self.klasor.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            self.klasor.chmod(0o700)  # kayıtları yalnızca programı çalıştıran kullanıcı görsün
        self.satirlar = self._oku()
        self._temizle()
        self._yaz()

    def ekle(self, olay: Olay, temiz: Kare, kisiler: list[Kutu]) -> Kare:
        """Olayı kaydet, yakınlaştırılmış görüntüyü döndür."""
        an = datetime.now()
        ad = f"{an:%Y%m%d_%H%M%S_%f}"
        kare = ilgisizleri_gizle(temiz, kisiler, olay) if self.bulaniklastir else temiz.copy()
        yakin = yakinlastir(kare, olay.kutu)
        x, y, w, b = olay.kutu
        cv2.rectangle(kare, (x, y), (x + w, y + b), (40, 40, 230), 3)
        for tur, resim in (("yakin", yakin), ("sahne", kare)):
            yol = self.klasor / f"{ad}_{tur}.jpg"
            if not cv2.imwrite(str(yol), resim):
                log.error("Fotoğraf yazılamadı: %s", yol)
        self.satirlar.append({
            "zaman": an.isoformat(timespec="seconds"), "tur": olay.tur, "aciklama": olay.aciklama,
            "yakin": f"{ad}_yakin.jpg", "sahne": f"{ad}_sahne.jpg",
        })
        self._temizle()
        self._yaz()
        return yakin

    def _oku(self) -> list[dict[str, str]]:
        yol = self.klasor / "alarmlar.csv"
        if not yol.exists():
            return []
        with open(yol, encoding="utf-8", newline="") as f:
            hepsi = list(csv.DictReader(f))
        iyi = [s for s in hepsi if _gecerli(s)]
        if len(iyi) < len(hepsi):
            log.warning("%d bozuk kayıt atlandı", len(hepsi) - len(iyi))
        return iyi

    def _temizle(self) -> None:
        """Süresi dolan ve sınırı aşan kayıtları fotoğraflarıyla sil."""
        sinir = datetime.now() - timedelta(days=self.sakla_gun)
        kalan = [s for s in self.satirlar if datetime.fromisoformat(s["zaman"]) >= sinir][-self.en_cok_kayit :]
        tut = {id(s) for s in kalan}
        for s in self.satirlar:
            if id(s) not in tut:
                for k in ("yakin", "sahne"):
                    (self.klasor / s[k]).unlink(missing_ok=True)
        self.satirlar = kalan

    def _degistir(self, ad: str, icerik: str) -> None:
        """Yarım dosya kalmasın: önce geçiciye yaz, sonra tek hamlede değiştir."""
        gecici = self.klasor / f".{ad}.tmp"
        gecici.write_text(icerik, encoding="utf-8", newline="")
        os.replace(gecici, self.klasor / ad)

    def _yaz(self) -> None:
        satirlar = [",".join(ALANLAR)] + [
            ",".join('"' + s[a].replace('"', '""') + '"' for a in ALANLAR) for s in self.satirlar
        ]
        self._degistir("alarmlar.csv", "\r\n".join(satirlar) + "\r\n")
        self._degistir("index.html", sayfa(self.satirlar))


def sayfa(satirlar: list[dict[str, str]]) -> str:
    def kart(s: dict[str, str]) -> str:
        g = {k: html.escape(v) for k, v in s.items()}
        return (
            f'<article><header><h2>{g["tur"]}</h2><time>{g["zaman"].replace("T", " ")}</time></header>'
            f'<p>{g["aciklama"]}</p>'
            f'<div><img src="{g["yakin"]}" alt="Yakın görüntü"><img src="{g["sahne"]}" alt="Tüm sahne"></div></article>'
        )

    govde = "".join(kart(s) for s in reversed(satirlar[-100:])) or "<p>Henüz alarm yok.</p>"
    return SAYFA.format(sayi=len(satirlar), govde=govde)


SAYFA = """<!doctype html>
<html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'">
<meta http-equiv="refresh" content="5"><title>Bekçi olay ekranı</title><style>
body{{margin:0;background:#15181d;color:#f1f1ee;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:24px 18px}}
article{{background:#20252d;border-radius:8px;margin:16px 0;padding:16px}}
header{{display:flex;justify-content:space-between;gap:4px 16px;flex-wrap:wrap}}
h1,h2{{margin:0}}h2{{font-size:19px;color:#ff7468}}time{{color:#b9bec6}}p{{margin:4px 0 0}}
article div{{display:flex;gap:12px;margin-top:12px;flex-wrap:wrap}}
img{{height:280px;max-width:100%;object-fit:contain;background:#000;border-radius:4px}}
</style><main><h1>Olay ekranı</h1>
<p>{sayi} alarm. En yenisi üstte, sayfa 5 saniyede bir yenilenir.</p>{govde}</main></html>"""
