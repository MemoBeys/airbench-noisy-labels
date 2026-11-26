"""Figür üreticileri için ortak yardımcılar. Veri YALNIZ evidence/evidence.json'dan okunur; o defter
WS/runs/*/metrics.json, egri.json ve WS/sonuclar/*.csv'den evidence/scripts/build_evidence.py ile türetilir."""
import json, os
import numpy as np
from scipy import stats

M = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # paper_analysis/
DATA = f"{M}/figures/data"
os.makedirs(DATA, exist_ok=True)
_EV = json.load(open(f"{M}/evidence/evidence.json"))
K = {k["id"]: k for k in _EV["kayitlar"]}
KOS = ["sym0", "sym20", "sym40", "asym20", "asym40"]


def E(i):
    k = K[i]
    assert k.get("durum", "gecerli") == "gecerli", i
    return k


def hu(x, d):
    """Makalenin yuvarlama kuralı: half-up (eşitlikte sıfırdan uzağa); kayan nokta artığı 9 ondalıkta temizlenir."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def ga95(v):
    v = np.asarray(v, float)
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def yaz(ad, basliklar, satirlar, kaynak_ids):
    p = f"{DATA}/{ad}.dat"
    with open(p, "w") as f:
        f.write(f"# uretici: figures/scripts; kanit id'leri: {', '.join(sorted(set(kaynak_ids)))[:4000]}\n")
        f.write(",".join(basliklar) + "\n")
        for s in satirlar:
            f.write(",".join(str(x) for x in s) + "\n")
    print("yazıldı:", p, len(satirlar), "satır")
