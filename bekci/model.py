"""YOLO modelini güvenli biçimde yükler ve çalıştırır.

`.pt` dosyaları pickle içerir: güvenilmeyen bir dosyayı yüklemek, içindeki kodu çalıştırmak demektir.
Bu yüzden hazır model sabitlenmiş SHA-256 özetiyle, kullanıcının modeli de verdiği özetle doğrulanır.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

from .ayarlar import Ayarlar
from .turler import Kare, Nesne, Tespit

log = logging.getLogger(__name__)

MODEL_ADI = "yolo11s.pt"
MODEL_URL = f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{MODEL_ADI}"
MODEL_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
EN_BUYUK = 200 * 1024 * 1024

NESNELER = {"knife": "bıçak", "baseball bat": "sopa", "scissors": "makas"}


class ModelHatasi(RuntimeError):
    """Model bulunamadı ya da doğrulanamadı."""


def ozet(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        while parca := f.read(1 << 20):
            h.update(parca)
    return h.hexdigest()


def dogrula(yol: Path, beklenen: str) -> Path:
    if not yol.is_file():
        raise ModelHatasi(f"Model bulunamadı: {yol}")
    if not hmac.compare_digest(ozet(yol), beklenen.strip().lower()):
        raise ModelHatasi(f"{yol.name} beklenen dosya değil (SHA-256 uyuşmuyor), yüklenmedi")
    return yol


def hazir_model(klasor: Path) -> Path:
    """Hazır modeli gerekirse indir. Doğrulanmayan dosya asla yerine konmaz."""
    yol = klasor / MODEL_ADI
    if yol.exists():
        return dogrula(yol, MODEL_SHA256)
    klasor.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".indiriliyor")
    log.info("Model indiriliyor: %s", MODEL_URL)
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as cevap, open(gecici, "wb") as f:  # nosec B310
            toplam = 0
            while parca := cevap.read(1 << 20):
                toplam += len(parca)
                if toplam > EN_BUYUK:
                    raise ModelHatasi("İndirilen dosya beklenenden büyük")
                f.write(parca)
        dogrula(gecici, MODEL_SHA256)
        os.replace(gecici, yol)
    except OSError as e:
        raise ModelHatasi(f"Model indirilemedi: {e}") from e
    finally:
        gecici.unlink(missing_ok=True)
    return yol


class YoloTespitci:
    def __init__(self, ayar: Ayarlar, model: Path, silah_modeli: Path | None = None) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]
        except ImportError as e:
            raise ModelHatasi('YOLO kurulu değil: pip install -e ".[yolo]"') from e
        self.ayar = ayar
        self.model = YOLO(str(model))
        self.siniflar = [i for i, ad in self.model.names.items() if ad == "person" or ad in NESNELER]
        self.silah = YOLO(str(silah_modeli)) if silah_modeli else None

    def bul(self, kare: Kare) -> Tespit:
        t = Tespit()
        for n in self._calistir(self.model, kare, self.siniflar):
            if n.ad != "person":
                t.nesneler.append(Nesne(NESNELER[n.ad], n.guven, n.kutu))
            elif n.guven >= self.ayar.kisi_esik:
                t.kisiler.append(n.kutu)
        if self.silah is not None:  # bu modeldeki bütün sınıflar tehlikeli sayılır
            t.nesneler.extend(self._calistir(self.silah, kare, None))
        return t

    def _calistir(self, model: Any, kare: Kare, siniflar: list[int] | None) -> list[Nesne]:
        s = model.predict(kare, conf=self.ayar.nesne_esik, classes=siniflar, verbose=False)[0].boxes
        return [
            Nesne(model.names[int(c)], float(g), (int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
            for c, g, (x1, y1, x2, y2) in zip(s.cls.tolist(), s.conf.tolist(), s.xyxy.tolist(), strict=True)
        ]
