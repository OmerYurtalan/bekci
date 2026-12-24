"""Doğru cevabı bilinen yapay sahnede ölçüm.

Hedefler bir duvarın arkasından geçer. Görünmedikleri sırada tahminin hatası,
"son görüldüğü yerde duruyor" varsayımıyla karşılaştırılır.
"""
import numpy as np

from bekci.takipci import Takipci

DUVAR = (300, 400)
W, H = 40, 80


def sahne(rng, kare=170, adet=4):
    """Her hedef için gerçek yol: yaklaşık sabit hız, küçük rastgele ivme."""
    yollar = []
    for i in range(adet):
        sag = rng.random() < 0.5
        p = np.array([rng.uniform(20, 120) if sag else rng.uniform(580, 680), 90 + i * 110.0])
        v = np.array([rng.uniform(4, 6) * (1 if sag else -1), rng.uniform(-0.3, 0.3)])
        yol = []
        for _ in range(kare):
            v = v + rng.normal(0, 0.06, 2)
            p = p + v
            yol.append(p.copy())
        yollar.append(np.array(yol))
    return yollar


def dene(tohum):
    rng = np.random.default_rng(tohum)
    yollar, takipci = sahne(rng), Takipci(en_az_gorulme=5, en_cok_kayip=45)
    kalman, sabit, basari = [], [], 0
    once = [None] * len(yollar)
    sonra = [None] * len(yollar)
    son = [None] * len(yollar)
    for t in range(len(yollar[0])):
        kutular = []
        for i, yol in enumerate(yollar):
            x = yol[t][0]
            gizli = DUVAR[0] < x < DUVAR[1]
            if not gizli and rng.random() > 0.05:                  # %5 tespit kaçırma
                gx, gy = yol[t] + rng.normal(0, 3, 2)              # 3 piksel ölçüm gürültüsü
                kutular.append((gx - W / 2, gy - H / 2, W, H))
                son[i] = np.array([gx, gy])
        hedefler = takipci.guncelle(kutular)
        for i, yol in enumerate(yollar):
            x = yol[t][0]
            yakin = min(hedefler, key=lambda h: np.hypot(*(h.kalman.konum - yol[t])), default=None)
            if DUVAR[0] < x < DUVAR[1]:
                h = next((h for h in hedefler if h.no == once[i]), None)
                if h is not None:
                    kalman.append(np.hypot(*(h.kalman.konum - yol[t])))
                    sabit.append(np.hypot(*(son[i] - yol[t])))
            elif yakin is not None and np.hypot(*(yakin.kalman.konum - yol[t])) < 30:
                girdi = son[i] is not None and (x <= DUVAR[0]) == (yol[0][0] < DUVAR[0])
                if girdi:
                    once[i] = yakin.no
                else:
                    sonra[i] = yakin.no
    gecen = [i for i in range(len(yollar)) if once[i] is not None and sonra[i] is not None]
    basari = sum(once[i] == sonra[i] for i in gecen)
    return kalman, sabit, basari, len(gecen)


def main(adet=200):
    k, s, b, g = [], [], 0, 0
    for tohum in range(adet):
        a1, a2, a3, a4 = dene(tohum)
        k, s, b, g = k + a1, s + a2, b + a3, g + a4
    print(f"{adet} sahne, duvarın arkasından {g} geçiş")
    print(f"Görünmezken ortalama hata: Kalman {np.mean(k):.1f} px, son konum {np.mean(s):.1f} px")
    print(f"Çıkınca aynı kimlikle tanınan: %{100 * b / g:.1f} ({b}/{g})")
    return np.mean(k), np.mean(s), b / g


if __name__ == "__main__":
    main()
