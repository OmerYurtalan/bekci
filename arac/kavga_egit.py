"""Kavga modelini eğitir ve dürüst biçimde ölçer.

    git clone https://github.com/seymanurakti/fight-detection-surv-dataset veri/kavga
    python arac/kavga_egit.py veri/kavga --sokak veri/vtest.avi --kutular kutular.json --yaz

Aynı YouTube videosundan kesilen klipler hep birlikte ya eğitimde ya testtedir. Süre kuralı da
klipler ileri geri oynatılıp 8 saniyeye uzatılarak, o klibi görmemiş ağırlıklarla ölçülür.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from bekci.ayarlar import Ayarlar
from bekci.kavga import AGIRLIK, KavgaTespiti
from bekci.kurallar import SureKurali

KARE_HIZI, UZAT = 8, 8.0
SOKAK_EGITIM, SOKAK_TEST = 38.0, 42.0  # sokak videosunun ilk kısmı eğitime, son kısmı teste


def kutulari_cikar(yollar, onbellek):
    kutular = json.loads(onbellek.read_text()) if onbellek.exists() else {}
    eksik = [y for y in yollar if y.name not in kutular]
    if eksik:
        from ultralytics import YOLO

        model = YOLO("yolo11n.pt")
        for yol in eksik:
            v, liste, i = cv2.VideoCapture(str(yol)), [], 0
            fps = v.get(cv2.CAP_PROP_FPS) or 30
            adim = max(1, round(fps / KARE_HIZI))
            while (okunan := v.read())[0]:
                if i % adim == 0:
                    b = model.predict(okunan[1], classes=[0], conf=0.3, verbose=False)[0].boxes.xyxy.tolist()
                    liste.append([i, i / fps, [[int(a), int(c), int(d - a), int(e - c)] for a, c, d, e in b]])
                i += 1
            kutular[yol.name] = liste
        onbellek.write_text(json.dumps(kutular))
    return kutular


def _ozellik(kareler, saniye, dolmali=True):
    k, sonuc = KavgaTespiti(saniye=saniye), []
    for an, kare, kutular in kareler:
        k.guncelle(kare, kutular, an)
        oz = k.ozellikler()
        dolu = not dolmali or (bool(k._gecmis) and an - k._gecmis[0][0] >= 0.6 * saniye)
        sonuc.append((an, None if oz is None or not dolu else oz.tolist()))
    return sonuc


def isle(is_):
    """(ad, klibin tek özeti, uzatılmış klipte zaman serisi)"""
    yol, kutular, uzat = is_
    v, an_kutu, kareler, i = cv2.VideoCapture(str(yol)), {i: (t, b) for i, t, b in kutular}, [], 0
    while (okunan := v.read())[0]:
        if i in an_kutu:
            t, b = an_kutu[i]
            kareler.append((t, okunan[1], [tuple(k) for k in b]))
        i += 1
    if not uzat:
        return yol.name, None, _ozellik(kareler, 2.0)
    ozet = _ozellik(kareler, 60.0, dolmali=False)[-1][1]  # klibin tamamı
    dt = kareler[1][0] - kareler[0][0]
    tur = kareler + kareler[-2:0:-1]
    uzun = [(j * dt, *tur[j % len(tur)][1:]) for j in range(int(UZAT / dt))]
    return yol.name, ozet, _ozellik(uzun, 2.0)


def kaynaklar(liste):
    """Klip adı -> geldiği video."""
    kaynak, simdi = {}, "?"
    for satir in liste.read_text().splitlines():
        if satir.startswith("http"):
            simdi = satir.split("&")[0].strip()
        if m := re.match(r"((?:no)?fi\d+)\s*:", satir.strip()):
            kaynak[m[1]] = simdi
    kaynak |= {f"nofi{i:03d}": "CamNet" for i in range(62, 77)} | {f"nofi{i:03d}": "Synopsis" for i in range(77, 92)}
    return kaynak


def egit(x, y, l2=1.0):
    ort, std = x.mean(0), x.std(0) + 1e-6
    z = np.c_[(x - ort) / std, np.ones(len(x))]
    denge = np.where(y == 1, 0.5 / (y == 1).mean(), 0.5 / (y == 0).mean())
    w = np.zeros(z.shape[1])
    for _ in range(4000):
        p = 1 / (1 + np.exp(-z @ w))
        w -= 0.1 * (z.T @ (denge * (p - y)) / len(y) + l2 / len(y) * np.r_[w[:-1], 0])
    return ort, std, w


def olasilik(m, x):
    ort, std, w = m
    return 1 / (1 + np.exp(-(((x - ort) / std) @ w[:-1] + w[-1])))


def alarm(m, seri, esik):
    a, n = Ayarlar(), 0
    kural = SureKurali(a.kavga_sure, a.kavga_bekle, a.kavga_bosluk)
    for an, oz in seri:
        n += kural.guncelle(oz is not None and olasilik(m, np.array(oz)) > esik, an)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("veri", type=Path)
    p.add_argument("--sokak", type=Path, required=True)
    p.add_argument("--kutular", type=Path, default=Path("kutular.json"))
    p.add_argument("--yaz", action="store_true", help="ağırlıkları pakete yaz")
    a = p.parse_args()
    klipler = sorted(a.veri.glob("*/*.mp4"))
    kutular = kutulari_cikar([*klipler, a.sokak], a.kutular)
    with ProcessPoolExecutor() as havuz:
        hepsi = list(havuz.map(isle, [(y, kutular[y.name], y != a.sokak) for y in [*klipler, a.sokak]]))
    sokak = hepsi.pop()[2]
    kaynak = kaynaklar(a.veri / "videos.txt")
    grup = np.array([kaynak[ad[:-4]] for ad, *_ in hepsi])
    y = np.array([not ad.startswith("no") for ad, *_ in hepsi], float)
    var = np.array([o is not None for _, o, _ in hepsi])
    x = np.array([o or [0] * 6 for _, o, _ in hepsi], float)
    ek = np.array([o for t, o in sokak[8::8] if o and t < SOKAK_EGITIM])

    def ogren(sec):
        return egit(np.r_[x[sec & var], ek], np.r_[y[sec & var], np.zeros(len(ek))])

    esikler, tekil, uzun, auc = (0.5, 0.6, 0.7, 0.8), [], [], []
    for tohum in range(10):
        adlar = np.random.default_rng(tohum).permutation(sorted(set(grup)))
        pr, al = np.zeros(len(y)), np.zeros((len(esikler), len(y)))
        for k in range(5):
            test = np.isin(grup, adlar[k::5])
            m = ogren(~test)
            pr[test & var] = olasilik(m, x[test & var])
            for i in np.flatnonzero(test):
                al[:, i] = [alarm(m, hepsi[i][2], e) > 0 for e in esikler]
        tekil.append([[(pr > e)[y == s].mean() for s in (1, 0)] for e in esikler])
        uzun.append([[al[j][y == s].mean() for s in (1, 0)] for j in range(len(esikler))])
        f = pr[y == 1][:, None] - pr[y == 0]
        auc.append((f > 0).mean() + 0.5 * (f == 0).mean())
    son = ogren(np.ones(len(y), bool))
    test_sokak = [(t, o) for t, o in sokak if t >= SOKAK_TEST]
    print(f"{len(klipler)} klip, {len(set(grup))} kaynak, AUC {np.mean(auc):.2f}")
    print("eşik | klip: kavga, normal | 2 sn kuralıyla alarm: kavga, normal | sokak (son yarı)")
    for e, (k1, n1), (k2, n2) in zip(esikler, np.mean(tekil, 0), np.mean(uzun, 0), strict=True):
        print(f"{e}  | %{100*k1:.0f}, %{100*n1:.0f} | %{100*k2:.0f}, %{100*n2:.0f} | {alarm(son, test_sokak, e)}")
    if a.yaz:
        ort, std, w = son
        d = {"ort": ort.tolist(), "std": std.tolist(), "w": w[:-1].tolist(), "sabit": float(w[-1])}
        AGIRLIK.write_text(json.dumps(d, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
