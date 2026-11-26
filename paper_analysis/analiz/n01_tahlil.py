#!/usr/bin/env python3
"""N01 tahlili — ön-kayıt belgesindeki (analiz/faz7/N01_onkayit.md, commit afc872d) okuma kurallarını ham koşumlara uygular.
Çıktı: analiz/faz7/n01_sonuc.json. Yuvarlama: yarım-yukarı (makale kuralı)."""
import glob, json, os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
from scipy import stats
WS = Path(os.environ.get("DENEY_WS", Path(__file__).resolve().parents[2] / "ws"))
M = Path(__file__).resolve().parents[1]  # paper_analysis/
def hu(x, d=2): return float(Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))
def run(v, s):
    L = sorted(glob.glob(str(WS / "runs" / f"*_{v}_s{s}")))
    assert len(L) == 1, (v, s, L)
    d = json.load(open(Path(L[0]) / ".done")); assert d["rc"] == 0, (v, s)
    m = json.load(open(Path(L[0]) / "metrics.json")); m["_id"] = Path(L[0]).name; return m
def seri(v, k): return np.array([run(v, s)[k] for s in range(5)], float)
def ga(x):
    x = np.asarray(x, float); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean() - h, x.mean() + h
def kiyas(a, b):  # a − b, puan
    d = (a - b) * 100
    return {"delta": hu(d.mean()), "delta_ham": float(d.mean()), "ga95": [hu(v) for v in ga(d)],
            "p_eslestirilmis": float(stats.ttest_rel(a, b).pvalue), "p_welch": float(stats.ttest_ind(a, b, equal_var=False).pvalue),
            "yon_5te": int((d > 0).sum()), "tohum_farklari": [hu(v) for v in d]}
def karar(k):
    if k["delta_ham"] <= 0: return "bırakıldı"
    if k["delta_ham"] >= 0.3 and k["p_eslestirilmis"] < 0.05 and k["p_welch"] < 0.05 and k["yon_5te"] == 5: return "sürdürüldü"
    return "incelemeye alındı"
O = {"onkayit": "analiz/faz7/N01_onkayit.md (commit afc872d, 2026-11-26 22:21:32 +0300)", "kosumlar": {}}
mu8 = seri("baseline-c10n-worst", "train_fit_noisy") * 100
lo, up = ga(mu8)
ez = ("sınırlıyor" if up < 17.60 else "sınırlamıyor" if lo > 33.63 else "ara durum")
O["mu8_worst"] = {"ort": hu(mu8.mean()), "ga95": [hu(lo), hu(up)], "tohumlar": [hu(v) for v in mu8],
                  "okuma": ez, "kural": "GA üst < 17.60 → sınırlıyor; GA alt > 33.63 → sınırlamıyor; arada → ara durum",
                  "ongoru_bandi": [5.46, 33.63], "bant_icinde": bool(5.46 < mu8.mean() < 33.63)}
for kos in ("c10n-worst", "c10n-aggre"):
    b, h = seri(f"baseline-{kos}", "val_acc"), seri(f"h02-relabel-{kos}", "val_acc")
    k = kiyas(h, b); k["temel_ort"] = hu(b.mean() * 100); k["h02_ort"] = hu(h.mean() * 100); k["karar"] = karar(k)
    k["mu8"] = hu(seri(f"baseline-{kos}", "train_fit_noisy").mean() * 100)
    k["gurultu_orani_train45k"] = None
    O[f"h02_{kos}"] = k
O["h02_c10n-worst"]["ongoru_bandi"] = [0.3, 3.0]; O["h02_c10n-aggre"]["ongoru_bandi"] = [-0.3, 0.8]
for kos in ("c10n-worst", "c10n-aggre"):
    k = O[f"h02_{kos}"]; lo_, hi_ = k["ongoru_bandi"]; k["bant_icinde"] = bool(lo_ <= k["delta_ham"] <= hi_)
b, h4 = seri("baseline-c10n-worst", "val_acc"), seri("h04-cleanlab-c10n-worst", "val_acc")
k4 = kiyas(h4, b); k4["h04_ort"] = hu(h4.mean() * 100)
k4["kat"] = hu(seri("h04-cleanlab-c10n-worst", "toplam_algoritmik_egitim_sn").mean() / seri("baseline-c10n-worst", "egitim_sure_sn").mean())
O["h04_c10n-worst"] = k4
mu32 = seri("e01-ep32-c10n-worst", "train_fit_noisy") * 100; v32 = seri("e01-ep32-c10n-worst", "val_acc") * 100
O["e32_c10n-worst"] = {"mu32_ort": hu(mu32.mean()), "mu32_ga95": [hu(v) for v in ga(mu32)], "val_acc_ort": hu(v32.mean()),
                       "val_acc_32_eksi_8": hu(v32.mean() - b.mean() * 100)}
O["ece"] = {v: hu(seri(v, "ece_val_tta2").mean(), 4) for v in ("baseline-c10n-worst", "h02-relabel-c10n-worst", "baseline-c10n-aggre", "h02-relabel-c10n-aggre")
            if "ece_val_tta2" in run(v, 0)}
man = json.load(open(WS / "data/data_manifest.json"))["gurultu"]["kosullar"]
for kos in ("c10n-worst", "c10n-aggre"):
    O[f"h02_{kos}"]["gurultu_orani_train45k"] = hu(man[f"{kos}_s0"]["train_oran"] * 100)
for v in ("baseline-c10n-worst", "baseline-c10n-aggre", "h02-relabel-c10n-worst", "h02-relabel-c10n-aggre", "h04-cleanlab-c10n-worst", "e01-ep32-c10n-worst"):
    O["kosumlar"][v] = [run(v, s)["_id"] for s in range(5)]
(M / "analiz/n01_sonuc.json").write_text(json.dumps(O, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in O.items() if k != "kosumlar"}, ensure_ascii=False, indent=1))
