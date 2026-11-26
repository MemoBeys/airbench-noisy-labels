"""F4b — epoch-içi temiz-val doğruluğu (TTA'sız, egri.json), baseline vs H02 öğrencisi, sym40 ve asym40; ort ± std (5 seed)."""
from _ortak import E, yaz
import numpy as np

rows, ids = [], []
for k in ["sym40", "asym40"]:
    for ep in range(8):
        r = [k, ep + 1]
        for y in ["baseline", "H02"]:
            v = [E(f"E-{y}-{k}-s{s}-ep{ep}")["deger"] * 100 for s in range(5)]
            ids += [f"E-{y}-{k}-s{s}-ep{ep}" for s in range(5)]
            r += [round(float(np.mean(v)), 3), round(float(np.std(v, ddof=1)), 3)]
        rows.append(r)
yaz("f4b_egri", ["kosul", "epoch", "b_ort", "b_std", "h_ort", "h_std"], rows, ids)
