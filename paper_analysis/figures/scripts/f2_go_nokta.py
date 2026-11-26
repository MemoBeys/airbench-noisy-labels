"""F2 — GO (4 gürültülü koşulun seed-başı ortalaması) nokta-aralık: seed noktaları + ort. ± %95 GA, val ve test."""
from _ortak import E, ga95, yaz
import numpy as np

YON = ["baseline", "H02", "H04"]
nok, oz, ids = [], [], []
for xi, y in enumerate(YON, start=1):
    for kume, off in (("VAL", -0.17), ("TEST", 0.17)):
        a = E(f"A-{kume}-{y}-GO-acc"); ids.append(a["id"])
        v = a["seed_degerleri"]
        for j, x in enumerate(v):
            nok.append([kume.lower(), xi, round(xi + off + 0.035 * (j - 2), 3), x])
        oz.append([kume.lower(), xi, round(xi + off - 0.0, 3), a["ort"], round(ga95(v), 4)])
yaz("f2_nokta", ["kume", "m", "x", "go"], nok, ids)
yaz("f2_ozet", ["kume", "m", "x", "ort", "ga"], oz, ids)
