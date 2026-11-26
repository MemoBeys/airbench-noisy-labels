"""F5 — E01 epoch taraması (8/16/32 epoch, taban reçete, val-only): (a) temiz-val doğruluğu (TTA2),
(b) gürültülü eğitim örneklerinde ezber (train_fit_noisy). Seed noktaları + ort. ± std (n=5).
Veri YALNIZ evidence.json'daki A-E01-* kayıtlarından (seed_degerleri / ort / std)."""
from _ortak import E, yaz

KOS = ["sym0", "sym40", "asym40"]
EP = [8, 16, 32]
JIT = [0.91, 0.955, 1.0, 1.045, 1.09]          # log2 eksende çarpımsal yatay kaydırma (yalnız görsel)
nok, oz, ids = [], [], []
for k in KOS:
    for e in EP:
        a = E(f"A-E01-ep{e}-{k}-val_acc"); ids.append(a["id"])
        z = E(f"A-E01-ep{e}-{k}-train_fit_noisy") if k != "sym0" else None
        if z:
            ids.append(z["id"])
        for j in range(5):
            nok.append([k, e, round(e * JIT[j], 3), a["seed_degerleri"][j], z["seed_degerleri"][j] if z else "nan"])
        oz.append([k, e, a["ort"], a["std"], z["ort"] if z else "nan", z["std"] if z else "nan"])
yaz("f5_nokta", ["kosul", "epoch", "x", "acc", "ezber"], nok, ids)
yaz("f5_ozet", ["kosul", "epoch", "acc_ort", "acc_std", "ez_ort", "ez_std"], oz, ids)
