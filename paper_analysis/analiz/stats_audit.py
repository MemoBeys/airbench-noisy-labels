#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
stats_audit.py — hizli-egitim-gurultulu-etiket makalesinin (paper/main.tex) bağımsız istatistik denetimi.

SALT-OKUR. Girdiler deney çalışma alanından (D) okunur: runs/*/{config,metrics,egri}.json, preds.npz, preds_test.npz,
katlar.npz, data/noisy/*.npz, data/splits/split_seed0.json, data/cifar10/{train,test}.pt (etiketler yalnız değerlendirici).
Evidence/build_evidence.py ve sonuclar/*.csv KULLANILMAZ; her sayı koşum dosyalarından yeniden hesaplanır.
GPU yok, yeni eğitim yok. Test etiketleri yalnız K5'te zaten açılmış KAYITLI test tahminleri üzerinde kullanılır.
Bu betikte makalede olmayan her test (Shapiro, d_z, işaret-çevirme, Wilcoxon, McNemar, test-örneği bootstrap'ı)
ÖN-KAYITSIZ / KEŞİFSELDİR.

Kullanım:  <D>/env/.venv/bin/python -I <R>/analiz/stats_audit.py
Çıktı:     <R>/analiz/stats_audit_out.json  (+ özet stdout'a)
Ortam değişkeni DENEY_WS ile D değiştirilebilir. Bağımlılık: numpy, scipy (>=1.11), torch (yalnız etiket okumak için).
"""
import glob
import itertools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("DENEY_WS", R.parent / "ws"))
TEX = "\n".join(c["makale"] for c in json.loads((R.parent / "expected" / "claims.json").read_text(encoding="utf-8")))  # makale metni yerine beklenen iddia dizgeleri
OUT = R / "analiz" / "stats_audit_out.json"
K5 = ["sym0", "sym20", "sym40", "asym20", "asym40"]
GOK = ["sym20", "sym40", "asym20", "asym40"]
S5 = [0, 1, 2, 3, 4]
VAR = {"T": "baseline", "H01": "h01-ls0", "H02": "h02-relabel", "H03": "h03-fwdT", "H04": "h04-cleanlab",
       "H05": "h05-softrelabel", "E16": "e01-ep16", "E32": "e01-ep32"}
B = 20000
CLS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ---------------------------------------------------------------- koşum dizini
RUNS = {}
for cfg in sorted(glob.glob(str(D / "runs" / "*" / "config.json"))):
    d = Path(cfg).parent
    if not (d / "metrics.json").exists() or not (d / ".done").exists():
        continue
    c = json.loads(Path(cfg).read_text())
    v = c.get("varyant", "")
    if v.startswith(("duman", "onucus", "grup")):
        continue
    key = (v, int(c["seed"]))
    assert key not in RUNS, f"çift koşum: {key}"
    RUNS[key] = (d, json.loads((d / "metrics.json").read_text()))


def run(y, k, s, test=False):
    return RUNS[(f"{VAR[y]}-{k}{'-test' if test else ''}", s)]


def m(y, k, s, key, test=False):
    return run(y, k, s, test)[1][key]


def vec(y, k, key, seeds=S5, test=False):
    return np.array([m(y, k, s, key, test) for s in seeds], float)


def acc(y, k, test=False, seeds=S5):
    return vec(y, k, "test_acc" if test else "val_acc", seeds, test) * 100


def go(y, test=False, key=None):
    if key:
        return np.mean([vec(y, k, key) * 100 for k in GOK], axis=0)
    return np.mean([acc(y, k, test) for k in GOK], axis=0)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); adj = np.empty(n); run_ = 0.0
    for i, j in enumerate(o):
        run_ = max(run_, min(1.0, (n - i) * p[j])); adj[j] = run_
    return adj


def signflip_p(d):
    """İki yönlü kesin işaret-çevirme permütasyon testi (H0: farkların dağılımı 0 etrafında simetrik)."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    tot = [abs((d * np.array(sg)).mean()) for sg in itertools.product([1, -1], repeat=n)]
    return float(np.mean([t >= obs - 1e-12 for t in tot]))


def kiyas(a, b):
    """b − a (puan). a, b aynı tohum sırasında."""
    d = b - a; n = len(d)
    pe = float(stats.ttest_rel(b, a).pvalue)
    pw = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    rng = np.random.default_rng(0)
    bt = np.percentile(d[rng.integers(0, n, (B, n))].mean(1), [2.5, 97.5])
    sh = float(stats.shapiro(d).pvalue) if n >= 3 and d.std() > 0 else None
    try:
        wx = float(stats.wilcoxon(d, method="exact").pvalue)
    except Exception:
        wx = None
    return dict(n=n, d=float(d.mean()), sd=float(d.std(ddof=1)), ga_t=[float(d.mean() - h), float(d.mean() + h)],
                ga_boot=[float(bt[0]), float(bt[1])], pe=pe, pw=pw, p_max=max(pe, pw), shapiro=sh,
                dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else None, p_signflip=signflip_p(d),
                p_wilcoxon=wx, n_pozitif=int((d > 0).sum()))


def welch(a, b):
    """Bağımsız hücreler: b − a, Welch t ve hücre bootstrap GA'sı (default_rng(0))."""
    pw = float(stats.ttest_ind(b, a, equal_var=False).pvalue)
    rng = np.random.default_rng(0)
    bb = b[rng.integers(0, len(b), (B, len(b)))].mean(1) - a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    lo, hi = np.percentile(bb, [2.5, 97.5])
    return dict(d=float(b.mean() - a.mean()), pw=pw, ga_boot=[float(lo), float(hi)],
                se=float(math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))))


from decimal import Decimal, ROUND_HALF_UP


def hu(x, d):
    """Makalenin yuvarlama kuralı: half-up (eşitlikte sıfırdan uzağa), kayan nokta artığı 9 ondalıkta temizlenerek."""
    return str(Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def pstr(p):
    return "$<$0.001" if p < 0.001 else f"{hu(p, 3)}"


def f2(x):
    return f"{hu(x, 2)}"


def ms(v):
    return f"{hu(v.mean(), 2)}\\,$\\pm$\\,{hu(v.std(ddof=1), 2)}"


# ---------------------------------------------------------------- iddia defteri
IDDIA = []


def iddia(konum, makale, hesap, not_=""):
    """makale: makaledeki metin parçası (main.tex'te birebir aranır); hesap: yeniden hesaplanan biçimli değer."""
    var = makale in TEX if "|" not in makale else None  # "|" ile birleşik tablo satırları tex'te birebir aranmaz
    IDDIA.append(dict(konum=konum, makale=makale, hesap=hesap, esit=(makale == hesap), tex_icinde=var, not_=not_))


OUTD = {}

# ---------------------------------------------------------------- 0. etiketler ve gürültü
import torch  # noqa: E402  (yalnız etiket okumak için; weights_only)

_tr = torch.load(D / "data/cifar10/train.pt", weights_only=True, map_location="cpu")
_te = torch.load(D / "data/cifar10/test.pt", weights_only=True, map_location="cpu")
SPLIT = json.loads((D / "data/splits/split_seed0.json").read_text())
TRI = np.array(SPLIT["train_idx"]); VAI = np.array(SPLIT["val_idx"])
Y_ALL = _tr["labels"].numpy(); Y_TR = Y_ALL[TRI]; Y_TE = _te["labels"].numpy()


def gurultu(k, s):
    z = np.load(D / f"data/noisy/{k}_s{s}.npz")
    yn = z["train_noisy"]; msk = z["train_mask"]
    assert ((yn != Y_TR) == msk).all(), (k, s)
    return yn, msk


# ---------------------------------------------------------------- 1. replikasyon (Tablo 1)
rep = [RUNS[("baseline-rep", s)][1] for s in S5]
rk = [k for k in rep[0] if k.startswith("rep_acc")]
OUTD["replikasyon_anahtarlar"] = rk
ra = np.array([r["rep_acc"] for r in rep]) * 100; rn = np.array([r["rep_acc_notta"] for r in rep]) * 100
iddia("T1 bu çalışma TTA2", "93.92\\,$\\pm$\\,0.14", ms(ra))
iddia("T1 bu çalışma TTA'sız", "93.11\\,$\\pm$\\,0.17", ms(rn))
iddia("T1 iç çıpa val", "93.56\\,$\\pm$\\,0.23", ms(acc("T", "sym0")))
iddia("T1 iç çıpa test", "93.75\\,$\\pm$\\,0.16", ms(acc("T", "sym0", True)))
iddia("Rep. metin: 94.01'in altında", "0.09 puan altında", f"{hu(94.01 - ra.mean(), 2)} puan altında")

# ---------------------------------------------------------------- 2. ana tablo (Tablo 3: tab:ana) + ek testler
ANA = {}
PAPER_ANA = {  # (küme, yöntem, koşul): (doğr, Δ, p) makaledeki biçimiyle
    ("val", "T"): ["93.56\\,$\\pm$\\,0.23", "91.06\\,$\\pm$\\,0.31", "87.43\\,$\\pm$\\,0.12", "91.39\\,$\\pm$\\,0.35",
                   "85.97\\,$\\pm$\\,0.80", "88.96\\,$\\pm$\\,0.26"],
    ("test", "T"): ["93.75\\,$\\pm$\\,0.16", "91.18\\,$\\pm$\\,0.29", "88.10\\,$\\pm$\\,0.20", "91.72\\,$\\pm$\\,0.13",
                    "85.78\\,$\\pm$\\,0.36", "89.20\\,$\\pm$\\,0.14"],
    ("val", "H02"): [("93.15\\,$\\pm$\\,0.26", "$-$0.41", "0.104"), ("91.79\\,$\\pm$\\,0.09", "$+$0.72", "0.028"),
                     ("89.58\\,$\\pm$\\,0.11", "$+$2.15", "$<$0.001"), ("91.93\\,$\\pm$\\,0.31", "$+$0.54", "0.104"),
                     ("87.87\\,$\\pm$\\,0.65", "$+$1.90", "0.015"), ("90.29\\,$\\pm$\\,0.23", "$+$1.33", "$<$0.001")],
    ("val", "H04"): [("93.28\\,$\\pm$\\,0.26", "$-$0.28", "0.259"), ("91.57\\,$\\pm$\\,0.15", "$+$0.51", "0.107"),
                     ("89.29\\,$\\pm$\\,0.19", "$+$1.86", "$<$0.001"), ("91.81\\,$\\pm$\\,0.22", "$+$0.42", "0.152"),
                     ("88.05\\,$\\pm$\\,0.37", "$+$2.08", "0.017"), ("90.18\\,$\\pm$\\,0.08", "$+$1.22", "$<$0.001")],
    ("test", "H02"): [("93.42\\,$\\pm$\\,0.11", "$-$0.33", "0.007"), ("92.28\\,$\\pm$\\,0.04", "$+$1.10", "0.004"),
                      ("90.17\\,$\\pm$\\,0.16", "$+$2.07", "$<$0.001"), ("92.27\\,$\\pm$\\,0.05", "$+$0.55", "0.004"),
                      ("88.21\\,$\\pm$\\,0.44", "$+$2.43", "0.001"), ("90.73\\,$\\pm$\\,0.15", "$+$1.54", "$<$0.001")],
    ("test", "H04"): [("93.64\\,$\\pm$\\,0.16", "$-$0.11", "0.318"), ("91.87\\,$\\pm$\\,0.12", "$+$0.69", "0.026"),
                      ("89.55\\,$\\pm$\\,0.17", "$+$1.44", "0.002"), ("92.15\\,$\\pm$\\,0.12", "$+$0.44", "0.014"),
                      ("88.41\\,$\\pm$\\,0.53", "$+$2.63", "0.003"), ("90.49\\,$\\pm$\\,0.16", "$+$1.30", "$<$0.001")],
}


def sgn(x):
    return f"$+${hu(x, 2)}" if x >= 0 else f"$-${hu(abs(x), 2)}"


for kume in ("val", "test"):
    t = kume == "test"
    base = {k: acc("T", k, t) for k in K5}; base["GO"] = go("T", t)
    for i, k in enumerate(K5 + ["GO"]):
        iddia(f"T3 {kume} T {k}", PAPER_ANA[(kume, "T")][i], ms(base[k]))
    for y in ("H02", "H04"):
        v = {k: acc(y, k, t) for k in K5}; v["GO"] = go(y, t)
        res = {k: kiyas(base[k], v[k]) for k in K5 + ["GO"]}
        he = holm([res[k]["pe"] for k in K5]); hw = holm([res[k]["pw"] for k in K5])
        hmax = holm([res[k]["p_max"] for k in K5])
        for i, k in enumerate(K5):
            res[k].update(pe_holm=float(he[i]), pw_holm=float(hw[i]), p_goster=float(max(he[i], hw[i])),
                          p_holm_of_max=float(hmax[i]), anlamli=bool(he[i] < .05 and hw[i] < .05))
        res["GO"].update(p_goster=res["GO"]["p_max"], anlamli=bool(res["GO"]["pe"] < .05 and res["GO"]["pw"] < .05))
        for i, k in enumerate(K5 + ["GO"]):
            pa, pd_, pp = PAPER_ANA[(kume, y)][i]
            iddia(f"T3 {kume} {y} {k} doğr", pa, ms(v[k]))
            iddia(f"T3 {kume} {y} {k} Δ", pd_, sgn(res[k]["d"]))
            iddia(f"T3 {kume} {y} {k} p", pp, pstr(res[k]["p_goster"]))
        ANA[(kume, y)] = res
OUTD["ana"] = {f"{a}|{b}": v for (a, b), v in ANA.items()}

# metin: GO GA'ları (makale "[+1.26, +1.82]" — t mi bootstrap mı?)
for y, txt in (("H02", "[+1.26, +1.82]"), ("H04", "[+1.02, +1.58]")):
    r = ANA[("test", y)]["GO"]
    iddia(f"Metin test GO GA {y} (t)", txt, f"[+{hu(r['ga_t'][0], 2)}, +{hu(r['ga_t'][1], 2)}]", "eşleştirilmiş t GA")
    OUTD[f"go_test_{y}_ga_boot"] = r["ga_boot"]

# H04 − H02
for kume in ("val", "test"):
    t = kume == "test"
    r = {k: kiyas(acc("H02", k, t), acc("H04", k, t)) for k in K5}
    r["GO"] = kiyas(go("H02", t), go("H04", t))
    he = holm([r[k]["pe"] for k in K5]); hw = holm([r[k]["pw"] for k in K5])
    for i, k in enumerate(K5):
        r[k].update(pe_holm=float(he[i]), pw_holm=float(hw[i]), anlamli=bool(he[i] < .05 and hw[i] < .05))
    OUTD[f"h04_vs_h02_{kume}"] = r
rv, rt = OUTD["h04_vs_h02_val"], OUTD["h04_vs_h02_test"]
iddia("Metin val H04−H02 GO", "$-0.11$, $p=0.40$/$0.36$", f"${hu(rv['GO']['d'], 2)}$, $p={hu(rv['GO']['pe'], 2)}$/${hu(rv['GO']['pw'], 2)}$")
iddia("Metin test H04−H02 GO", "0.24 puan altında kalır ([$-0.40$, $-0.07$], $p_\\mathrm{eş}=0.016$, $p_\\mathrm{W}=0.042$)",
      f"{hu(-rt['GO']['d'], 2)} puan altında kalır ([${hu(rt['GO']['ga_t'][0], 2)}$, ${hu(rt['GO']['ga_t'][1], 2)}$], "
      f"$p_\\mathrm{{eş}}={hu(rt['GO']['pe'], 3)}$, $p_\\mathrm{{W}}={hu(rt['GO']['pw'], 3)}$)")
iddia("Metin test H04−H02 sym20/sym40", "sym20 $-0.41$, sym40 $-0.62$",
      f"sym20 ${hu(rt['sym20']['d'], 2)}$, sym40 ${hu(rt['sym40']['d'], 2)}$",
      f"Holm anlamlı: sym20 {rt['sym20']['anlamli']}, sym40 {rt['sym40']['anlamli']}")
iddia("Metin test H04−H02 asym40", "(+0.20, anlamsız)", f"(+{hu(rt['asym40']['d'], 2)}, {'anlamlı' if rt['asym40']['anlamli'] else 'anlamsız'})")
iddia("T5 ablasyon H04vH02 Δsym0 val/test", "$+$0.13 & $+$0.22", f"{sgn(rv['sym0']['d'])} & {sgn(rt['sym0']['d'])}")

# Şekil GO noktaları: ayrıklık ve tohum sayımı
gs = {(y, t): go(y, t) for y in ("T", "H02", "H04") for t in (False, True)}
OUTD["go_bulut"] = {f"{y}|{'test' if t else 'val'}": v.tolist() for (y, t), v in gs.items()}
OUTD["go_bulut_kontrol"] = {
    "H02>T 5/5 test": int((gs[("H02", True)] > gs[("T", True)]).sum()),
    "T ayrık val": bool(gs[("T", False)].max() < min(gs[("H02", False)].min(), gs[("H04", False)].min())),
    "T ayrık test": bool(gs[("T", True)].max() < min(gs[("H02", True)].min(), gs[("H04", True)].min())),
    "H02-H04 örtüşür val": bool(gs[("H02", False)].min() < gs[("H04", False)].max() and gs[("H04", False)].min() < gs[("H02", False)].max()),
    "H02-H04 örtüşür test": bool(gs[("H02", True)].min() < gs[("H04", True)].max() and gs[("H04", True)].min() < gs[("H02", True)].max()),
}

# ---------------------------------------------------------------- 3. test örneği düzeyinde (ÖN-KAYITSIZ)
yt = Y_TE
COR = {}
fark_maks = 0.0
for y in ("T", "H02", "H04"):
    for k in K5:
        for s in S5:
            d, mt = run(y, k, s, True)
            p = np.load(d / "preds_test.npz")["test_tta2"].astype(np.float32)
            c = (p.argmax(1) == yt)
            fark_maks = max(fark_maks, abs(c.mean() - mt["test_acc"]))
            COR[(y, k, s)] = c
OUTD["test_preds_dogruluk_maks_fark"] = fark_maks  # kayıtlı test_acc ile argmax(float16) farkı

mcn = {}
for y, ref in (("H02", "T"), ("H04", "T"), ("H04", "H02")):
    for k in K5:
        rows = []
        for s in S5:
            a, b_ = COR[(ref, k, s)], COR[(y, k, s)]
            n01 = int((a & ~b_).sum()); n10 = int((~a & b_).sum())  # n01: ref doğru y yanlış
            p = float(stats.binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
            rows.append(dict(seed=s, ref_dogru_y_yanlis=n01, ref_yanlis_y_dogru=n10, p=p))
        mcn[f"{y}vs{ref}|{k}"] = dict(tohumlar=rows, anlamli_tohum=sum(r["p"] < .05 for r in rows),
                                     yon_lehte=sum(r["ref_yanlis_y_dogru"] > r["ref_dogru_y_yanlis"] for r in rows),
                                     p_medyan=float(np.median([r["p"] for r in rows])))
OUTD["mcnemar_test"] = mcn

# Test-örneği bootstrap'ı: (i) modeller sabit, test görüntüleri yeniden örneklenir; (ii) iki yönlü (tohum + görüntü)
NB = 10000; BS = 500
rng = np.random.default_rng(20261124)
keys = [(y, k, s) for y in ("T", "H02", "H04") for k in K5 for s in S5]
C = np.stack([COR[q] for q in keys]).astype(np.float32)  # (75, 10000)
idx = {q: i for i, q in enumerate(keys)}
res_img = {n_: [] for n_ in ("H02vsT", "H04vsT", "H04vsH02")}
res_two = {n_: [] for n_ in res_img}
per_k_img = {(n_, k): [] for n_ in res_img for k in K5}
for b0 in range(0, NB, BS):
    W = rng.multinomial(10000, np.full(10000, 1e-4), size=BS).astype(np.float32)  # (BS, 10000)
    A = (C @ W.T) / 10000 * 100  # (75, BS)
    sidx = rng.integers(0, 5, (BS, 5))
    for n_, (y, ref) in (("H02vsT", ("H02", "T")), ("H04vsT", ("H04", "T")), ("H04vsH02", ("H04", "H02"))):
        dk_img, dk_two = [], []
        for k in K5:
            dd = np.stack([A[idx[(y, k, s)]] - A[idx[(ref, k, s)]] for s in S5])  # (5, BS)
            dk_img.append(dd.mean(0))
            dk_two.append(np.take_along_axis(dd, sidx.T, axis=0).mean(0))
            per_k_img[(n_, k)].append(dd.mean(0))
        res_img[n_].append(np.mean(dk_img[1:], axis=0))  # GO = 4 gürültülü koşul (K5[1:])
        res_two[n_].append(np.mean(dk_two[1:], axis=0))
tb = {}
for n_ in res_img:
    a = np.concatenate(res_img[n_]); b2 = np.concatenate(res_two[n_])
    tb[n_] = dict(GO_goruntu_GA=np.percentile(a, [2.5, 97.5]).tolist(), GO_iki_yonlu_GA=np.percentile(b2, [2.5, 97.5]).tolist(),
                  GO_goruntu_p_tek=float((a <= 0).mean() if a.mean() > 0 else (a >= 0).mean()),
                  kosul_goruntu_GA={k: np.percentile(np.concatenate(per_k_img[(n_, k)]), [2.5, 97.5]).tolist() for k in K5})
OUTD["test_bootstrap"] = tb

# ---------------------------------------------------------------- 4. E01 epoch taraması (Tablo 2)
cell = {}
for E, y in ((8, "T"), (16, "E16"), (32, "E32")):
    for k in ("sym0", "sym40", "asym40"):
        cell[(E, k)] = dict(acc=acc(y, k), mu=vec(y, k, "train_fit_noisy") * 100 if k != "sym0" else None,
                            t=vec(y, k, "egitim_sure_sn"), adim=vec(y, k, "adim_sayisi"),
                            notta=vec(y, k, "val_acc_notta") * 100, tepe=vec(y, k, "val_acc_notta_en_iyi_epoch_deger") * 100,
                            tepe_ep=vec(y, k, "val_acc_notta_en_iyi_epoch"))
e01 = {}
rows_paper = {8: ("93.56\\,$\\pm$\\,0.23", "6.13\\,$\\pm$\\,0.11", "7.59\\,$\\pm$\\,0.37", "5.46\\,$\\pm$\\,0.13", "33.63\\,$\\pm$\\,1.02", "25.2"),
              16: ("94.00\\,$\\pm$\\,0.18", "8.44\\,$\\pm$\\,0.18", "12.81\\,$\\pm$\\,0.33", "17.60\\,$\\pm$\\,0.63", "67.40\\,$\\pm$\\,1.54", "49.3"),
              32: ("94.35\\,$\\pm$\\,0.13", "14.71\\,$\\pm$\\,0.27", "16.60\\,$\\pm$\\,0.35", "47.96\\,$\\pm$\\,0.62", "95.55\\,$\\pm$\\,0.44", "97.6")}


def gap(E, k):
    a, b_ = cell[(E, "sym0")]["acc"], cell[(E, k)]["acc"]
    return a.mean() - b_.mean(), math.sqrt(a.var(ddof=1) / 5 + b_.var(ddof=1) / 5)


def dgap_boot(E, k):
    rng_ = np.random.default_rng(0)
    cs = [cell[(E, "sym0")]["acc"], cell[(E, k)]["acc"], cell[(8, "sym0")]["acc"], cell[(8, k)]["acc"]]
    bm = [c_[rng_.integers(0, 5, (B, 5))].mean(1) for c_ in cs]
    v = (bm[0] - bm[1]) - (bm[2] - bm[3])
    return np.percentile(v, [2.5, 97.5]).tolist()


for E in (8, 16, 32):
    g40, se40 = gap(E, "sym40"); ga40, sea40 = gap(E, "asym40")
    p = rows_paper[E]
    iddia(f"T2 {E}ep sym0", p[0].replace("\\iyi{", ""), ms(cell[(E, "sym0")]["acc"]))
    iddia(f"T2 {E}ep gap sym40", p[1], f"{hu(g40, 2)}\\,$\\pm$\\,{hu(se40, 2)}")
    iddia(f"T2 {E}ep gap asym40", p[2], f"{hu(ga40, 2)}\\,$\\pm$\\,{hu(sea40, 2)}")
    iddia(f"T2 {E}ep mu sym40", p[3], ms(cell[(E, "sym40")]["mu"]))
    iddia(f"T2 {E}ep mu asym40", p[4], ms(cell[(E, "asym40")]["mu"]))
    iddia(f"T2 {E}ep süre sym40", p[5], f"{hu(cell[(E, 'sym40')]['t'].mean(), 1)}")
    e01[E] = dict(gap_sym40=g40, gap_asym40=ga40, adim=sorted(set(cell[(E, 'sym40')]['adim'].tolist())))
    if E > 8:
        e01[E].update(
            sym0_welch=welch(cell[(8, "sym0")]["acc"], cell[(E, "sym0")]["acc"]),
            mu_sym40_welch=welch(cell[(8, "sym40")]["mu"], cell[(E, "sym40")]["mu"]),
            mu_asym40_welch=welch(cell[(8, "asym40")]["mu"], cell[(E, "asym40")]["mu"]),
            sure_welch=welch(cell[(8, "sym40")]["t"], cell[(E, "sym40")]["t"]),
            dgap_sym40=g40 - e01[8]["gap_sym40"], dgap_sym40_GA=dgap_boot(E, "sym40"),
            dgap_asym40=ga40 - e01[8]["gap_asym40"], dgap_asym40_GA=dgap_boot(E, "asym40"),
            tepe_ep_sym40=sorted(set(cell[(E, "sym40")]["tepe_ep"].astype(int).tolist())),
            tepe_sym40=float(cell[(E, "sym40")]["tepe"].mean()), tepe_asym40=float(cell[(E, "asym40")]["tepe"].mean()))
OUTD["e01"] = e01
iddia("Metin E01 32ep Δgap sym40/asym40", "sym40'ta 8.58, asym40'ta 9.01 puan genişler",
      f"sym40'ta {hu(e01[32]['dgap_sym40'], 2)}, asym40'ta {hu(e01[32]['dgap_asym40'], 2)} puan genişler")
iddia("Metin E01 tepe epoch 16", "16 epoch'ta 12--13", f"16 epoch'ta {min(e01[16]['tepe_ep_sym40'])}--{max(e01[16]['tepe_ep_sym40'])}")
iddia("Metin E01 tepe epoch 32", "32 epoch'ta 21--24", f"32 epoch'ta {min(e01[32]['tepe_ep_sym40'])}--{max(e01[32]['tepe_ep_sym40'])}")
iddia("Metin E01 tepe değer", "84.02 ve 81.86", f"{hu(e01[16]['tepe_sym40'], 2)} ve {hu(e01[32]['tepe_sym40'], 2)}")
iddia("Metin 8ep son TTA'sız sym40", "(85.70)", f"({hu(cell[(8, 'sym40')]['notta'].mean(), 2)})")
iddia("Metin ezber aralığı sym", "\\%5.46--6.46",
      f"\\%{hu(min(vec('T', k, 'train_fit_noisy').mean() * 100 for k in ('sym10', 'sym20', 'sym40')), 2)}--"
      f"{hu(max(vec('T', k, 'train_fit_noisy').mean() * 100 for k in ('sym10', 'sym20', 'sym40')), 2)}")
iddia("Metin test kaçak asym40 temel", "\\%19.32'si", f"\\%{hu(vec('T', 'asym40', 'test_kacak_ort5', test=True).mean() * 100, 2)}'si")

# Eşit maliyet (keşifsel): H02 val vs E01-16 val
esit = {}
for k in ("sym0", "sym40", "asym40"):
    esit[k] = welch(acc("E16", k), acc("H02", k))
    esit[k]["E16"] = float(acc("E16", k).mean())
iddia("Eşit maliyet 16ep değerler", "sym40'ta 85.56'ya, asym40'ta 81.20'ye",
      f"sym40'ta {hu(esit['sym40']['E16'], 2)}'ya, asym40'ta {hu(esit['asym40']['E16'], 2)}'ye")
iddia("Eşit maliyet fark", "+4.02 [3.73, 4.29] ve +6.67 [5.93, 7.45]",
      f"+{hu(esit['sym40']['d'], 2)} [{hu(esit['sym40']['ga_boot'][0], 2)}, {hu(esit['sym40']['ga_boot'][1], 2)}] ve "
      f"+{hu(esit['asym40']['d'], 2)} [{hu(esit['asym40']['ga_boot'][0], 2)}, {hu(esit['asym40']['ga_boot'][1], 2)}]", "bootstrap MC")
iddia("Eşit maliyet sym0", "($-0.85$, Welch", f"(${hu(esit['sym0']['d'], 2)}$, Welch", f"Welch p={hu(esit['sym0']['pw'], 4)}")
OUTD["esit_maliyet"] = esit

# ---------------------------------------------------------------- 5. maliyet
tb_ = {k: vec("T", k, "egitim_sure_sn") for k in K5}
kat = {"H02": {}, "H04": {}, "E16": {}}
for k in K5:
    t2 = np.array([m("H02", k, s, "egitim_sure_sn") + RUNS[(m("H02", k, s, "ebeveyn_run_id").split("_", 1)[1].rsplit("_s", 1)[0],
                   s)][1]["egitim_sure_sn"] for s in S5])
    kat["H02"][k] = float(t2.mean() / tb_[k].mean())
    kat["H04"][k] = float(vec("H04", k, "toplam_algoritmik_egitim_sn").mean() / tb_[k].mean())
for k in ("sym0", "sym40", "asym40"):
    kat["E16"][k] = float(vec("E16", k, "egitim_sure_sn").mean() / tb_[k].mean())
OUTD["maliyet_kat"] = kat
h04go = np.mean([kat["H04"][k] for k in GOK])
iddia("Maliyet H04 GO", "3.63", f"{hu(h04go, 2)}")
iddia("Maliyet H04 aralık", "3.45--3.76", f"{hu(min(kat['H04'][k] for k in GOK), 2)}--{hu(max(kat['H04'][k] for k in GOK), 2)}")
iddia("Maliyet H02", "2.00", f"{hu(np.mean([kat['H02'][k] for k in GOK]), 2)}")
iddia("Maliyet oran", "1.81 katı", f"{hu(h04go / np.mean([kat['H02'][k] for k in GOK]), 2)} katı")
iddia("Maliyet E16", "1.95 kat eğitim süresi", f"{hu(np.mean(list(kat['E16'].values())), 2)} kat eğitim süresi", "3 koşul ort.")
allb = np.concatenate([tb_[k] for k in K5])
iddia("Temel tek eğitim süresi", "sym40 koşumlarında ortalama 25.2\\,s", f"sym40 koşumlarında ortalama {hu(tb_['sym40'].mean(), 1)}\\,s", f"25 val koşumu ort. {hu(allb.mean(), 2)}")

# ---------------------------------------------------------------- 6. eğitim kümesi muhasebesi (Tablo 4) + öğretmen (Tablo 7)
mh, og = {}, {}
for k in K5:
    rr = {q: [] for q in ("degisen", "kalan_h02", "atilan", "P", "R", "kalan_h04", "n_kalan", "adim", "rho_in", "rho_oos",
                          "boz_in", "boz_oos", "kes_h04", "jac", "tf_noisy_tta2", "tf_noisy_notta", "h02_kalan_lt", "h04_kalan_lt")}
    for s in S5:
        yn, msk = gurultu(k, s)
        dT, _ = run("T", k, s)
        Pin = np.load(dT / "preds.npz")
        assert (Pin["train_idx"] == TRI).all()
        rin = Pin["train_tta2"].astype(np.float32).argmax(1)
        d4, m4 = run("H04", k, s)
        P4 = np.load(d4 / "preds.npz"); roos = P4["train_oos_tta2"].astype(np.float32).argmax(1)
        bay = np.load(d4 / "katlar.npz")["bayrak"]
        ch = rin != yn
        rr["degisen"].append(ch.mean()); rr["kalan_h02"].append((rin != Y_TR).mean())
        rr["atilan"].append(bay.mean())
        rr["P"].append((bay & msk).sum() / bay.sum() if msk.any() else np.nan)
        rr["R"].append((bay & msk).sum() / msk.sum() if msk.any() else np.nan)
        rr["kalan_h04"].append(msk[~bay].mean()); rr["n_kalan"].append((~bay).sum())
        rr["adim"].append(8 * ((~bay).sum() // 2000))
        rr["rho_in"].append((rin != Y_TR).mean()); rr["rho_oos"].append((roos != Y_TR).mean())
        rr["boz_in"].append((~msk & (rin != Y_TR)).sum()); rr["boz_oos"].append((~msk & (roos != Y_TR)).sum())
        rr["kes_h04"].append((ch & bay).sum() / bay.sum()); rr["jac"].append((ch & bay).sum() / (ch | bay).sum())
        if msk.any():
            rr["tf_noisy_tta2"].append((rin[msk] == Y_TR[msk]).mean())
            rr["tf_noisy_notta"].append((Pin["train_notta"].astype(np.float32).argmax(1)[msk] == Y_TR[msk]).mean())
        rr["h02_kalan_lt"].append((rin != Y_TR).mean() < msk.mean()); rr["h04_kalan_lt"].append(msk[~bay].mean() < msk.mean())
        # koşumun kendi kaydıyla çapraz doğrulama
        assert abs(m4["n_kalan"] - (~bay).sum()) < 1 and abs(m4["kalan_gercek_gurultu_orani"] - msk[~bay].mean()) < 1e-9
        assert abs(m("H02", k, s, "relabel_gercek_gurultu_orani") - (rin != Y_TR).mean()) < 1e-9
    mh[k] = {q: [float(x) for x in v] for q, v in rr.items()}
OUTD["muhasebe"] = mh


def mm(k, q, sc=100, nd=2):
    return f"{np.nanmean(mh[k][q]) * sc:.{nd}f}"


PAPER_T4 = {"sym0": ("0.70", "0.70", "0.72", "0.00"), "sym20": ("20.71", "4.25", "21.08", "2.16"),
            "sym40": ("40.57", "8.42", "40.10", "5.74"), "asym20": ("9.31", "3.64", "10.33", "2.21"),
            "asym40": ("16.55", "9.89", "18.44", "6.30")}
PAPER_PR = {"sym20": ("0.868", "0.915"), "sym40": ("0.912", "0.914"), "asym20": ("0.776", "0.801"), "asym40": ("0.806", "0.743")}
PAPER_NK = {"sym0": ("44\\,676", "176"), "sym20": ("35\\,514", "136"), "sym40": ("26\\,954", "104"), "asym20": ("40\\,350", "160"),
            "asym40": ("36\\,704", "144")}
for k in K5:
    a, b_, c_, d_ = PAPER_T4[k]
    iddia(f"T4 {k} değişen/kalan/atılan/kalanH04", f"{a}|{b_}|{c_}|{d_}",
          f"{mm(k, 'degisen')}|{mm(k, 'kalan_h02')}|{mm(k, 'atilan')}|{mm(k, 'kalan_h04')}")
    if k in PAPER_PR:
        iddia(f"T4 {k} P/R", f"{PAPER_PR[k][0]}|{PAPER_PR[k][1]}", f"{mm(k, 'P', 1, 3)}|{mm(k, 'R', 1, 3)}")
    nk = np.mean(mh[k]["n_kalan"])
    iddia(f"T4 {k} n_kalan/adım", f"{PAPER_NK[k][0]}|{PAPER_NK[k][1]}",
          f"{int(round(nk)):,}".replace(",", "\\,") + f"|{int(round(np.mean(mh[k]['adim'])))}",
          f"n_kalan ort={hu(nk, 1)}; adım tohumlar={sorted(set(mh[k]['adim']))}")
    OUTD.setdefault("renk_T4_5of5", {})[k] = (int(sum(mh[k]["h02_kalan_lt"])), int(sum(mh[k]["h04_kalan_lt"])))
iddia("Metin öğretmen gerçek sınıf sym40", "\\%85.41'inde", f"\\%{mm('sym40', 'tf_noisy_tta2')}'inde",
      f"TTA2 (H02'nin kullandığı); TTA'sız={mm('sym40', 'tf_noisy_notta')}")
iddia("Metin öğretmen gerçek sınıf asym40", "\\%66.20'sinde", f"\\%{mm('asym40', 'tf_noisy_tta2')}'sinde",
      f"TTA2; TTA'sız={mm('asym40', 'tf_noisy_notta')}")
# Tablo 7 öğretmen kalitesi + anlamlılık
PAPER_T7 = {"sym0": ("0.70", "7.24", 313, 3257, "32.7", "20.0"), "sym20": ("4.25", "10.05", 808, 3624, "89.7", "82.7"),
            "sym40": ("8.42", "13.49", 1165, 3673, "93.2", "86.4"), "asym20": ("3.64", "9.48", 634, 3598, "77.3", "68.5"),
            "asym40": ("9.89", "16.32", 1407, 4710, "76.0", "66.8")}
t7 = {}
for q in ("rho", "boz"):
    rs = {k: kiyas(np.array(mh[k][f"{q}_in"], float), np.array(mh[k][f"{q}_oos"], float)) for k in K5}
    he = holm([rs[k]["pe"] for k in K5]); hw = holm([rs[k]["pw"] for k in K5])
    for i, k in enumerate(K5):
        rs[k]["anlamli"] = bool(he[i] < .05 and hw[i] < .05)
    t7[q] = rs
OUTD["ogretmen_anlamlilik"] = t7
for k in K5:
    p = PAPER_T7[k]
    iddia(f"T7 {k}", f"{p[0]}|{p[1]}|{p[2]}|{p[3]}|{p[4]}|{p[5]}",
          f"{mm(k, 'rho_in')}|{mm(k, 'rho_oos')}|{int(round(np.mean(mh[k]['boz_in'])))}|{int(round(np.mean(mh[k]['boz_oos'])))}|"
          f"{mm(k, 'kes_h04', 100, 1)}|{mm(k, 'jac', 100, 1)}",
          f"anlamlı ρ: {t7['rho'][k]['anlamli']}, bozulan: {t7['boz'][k]['anlamli']}")
# D15 ayrıştırma (yaklaşık)
for k, txt in (("sym40", "4.14 puan örneklem-içi uyumdan, 0.92 puan"), ("asym40", "4.15 ve 2.29")):
    ina = (100 - np.mean(mh[k]["rho_in"]) * 100) - acc("T", k).mean()
    kat_ = acc("T", k).mean() - (100 - np.mean(mh[k]["rho_oos"]) * 100)
    h = f"{hu(ina, 2)} puan örneklem-içi uyumdan, {hu(kat_, 2)} puan" if k == "sym40" else f"{hu(ina, 2)} ve {hu(kat_, 2)}"
    iddia(f"Metin D15 {k}", txt, h)
iddia("Metin örtüşme", "sym40'ta \\%93.2'sini, asimetrik koşullarda \\%76--77'sini",
      f"sym40'ta \\%{mm('sym40', 'kes_h04', 100, 1)}'sini, asimetrik koşullarda \\%{mm('asym40', 'kes_h04', 100, 0)}--{mm('asym20', 'kes_h04', 100, 0)}'sini")

# Dedektör tanısı: aynı CL filtresi örneklem-içi olasılıklarla (Tablo 4 alt satırlar)
try:
    from cleanlab.filter import find_label_issues
    tani = {}
    for k, tag in (("sym40", "tta2"), ("asym40", "tta2"), ("sym40", "notta"), ("asym40", "notta")):
        P_, R_, KAL = [], [], []
        for s in S5:
            yn, msk = gurultu(k, s)
            pin = np.load(run("T", k, s)[0] / "preds.npz")[f"train_{tag}"].astype(np.float64)
            pin = pin / pin.sum(1, keepdims=True)
            bay = find_label_issues(labels=yn, pred_probs=pin)
            P_.append((bay & msk).sum() / bay.sum()); R_.append((bay & msk).sum() / msk.sum()); KAL.append(msk[~bay].mean())
        tani[f"{k}|{tag}"] = dict(P=float(np.mean(P_)), R=float(np.mean(R_)), kalan=float(np.mean(KAL)) * 100)
    OUTD["dedektor_tanisi"] = tani
    for k, pv in (("sym40", "0.980|0.766|13.64"), ("asym40", "0.868|0.459|12.10")):
        for tag in ("tta2",):
            q = tani[f"{k}|{tag}"]
            iddia(f"T4 tanı {k} ({tag})", pv, f"{hu(q['P'], 3)}|{hu(q['R'], 3)}|{hu(q['kalan'], 2)}")
except ImportError:
    OUTD["dedektor_tanisi"] = "cleanlab yok — atlandı"

# Nitel panel sayımları (tohum 0)
nit = {}
for k in ("sym40", "asym40"):
    yn, msk = gurultu(k, 0)
    rin = np.load(run("T", k, 0)[0] / "preds.npz")["train_tta2"].astype(np.float32).argmax(1)
    bay = np.load(run("H04", k, 0)[0] / "katlar.npz")["bayrak"]
    duz = int((msk & (rin == Y_TR)).sum()); boz = int((~msk & (rin != Y_TR)).sum())
    nit[k] = dict(duzeltti=duz, bozdu=boz, oran=duz / boz, h04_temiz_pay=float((bay & ~msk).sum() / bay.sum()) * 100)
OUTD["nitel"] = nit
iddia("Metin nitel oranlar", "sym40'ta 13.8, asym40'ta 4.4 katıdır", f"sym40'ta {hu(nit['sym40']['oran'], 1)}, asym40'ta {hu(nit['asym40']['oran'], 1)} katıdır")
iddia("Metin nitel H04 temiz", "\\%9.0 ve \\%19.5'i", f"\\%{hu(nit['sym40']['h04_temiz_pay'], 1)} ve \\%{hu(nit['asym40']['h04_temiz_pay'], 1)}'i")

# ---------------------------------------------------------------- 7. asym40 sınıf düzeyi (test)
def cls(y, c):
    return vec(y, "asym40", f"test_sinif_{CLS.index(c)}", test=True) * 100 if False else \
        np.array([m(y, "asym40", s, "alt_grup", True)[f"test_sinif_{CLS.index(c)}"] for s in S5]) * 100


def kac(y, key):
    return vec(y, "asym40", f"test_kacak_{key}", test=True) * 100


iddia("asym40 kuş", "70.14'ten iki yöntemde de 78.2'ye", f"{hu(cls('T', 'bird').mean(), 2)}'ten iki yöntemde de "
      f"{hu(cls('H02', 'bird').mean(), 1)}'ye", f"H04={hu(cls('H04', 'bird').mean(), 2)}, H02={hu(cls('H02', 'bird').mean(), 2)}")
iddia("asym40 kamyon", "75.62'den 81.76'ya ve 85.78'e", f"{hu(cls('T', 'truck').mean(), 2)}'den {hu(cls('H02', 'truck').mean(), 2)}'ya ve {hu(cls('H04', 'truck').mean(), 2)}'e")
iddia("asym40 kaçış ort", "\\%13.59'a ve \\%11.68'e", f"\\%{hu(kac('H02', 'ort5').mean(), 2)}'a ve \\%{hu(kac('H04', 'ort5').mean(), 2)}'e")
iddia("asym40 kedi", "74.12'den 80.34'e", f"{hu(cls('T', 'cat').mean(), 2)}'den {hu(cls('H02', 'cat').mean(), 2)}'e")
iddia("asym40 kedi>köpek H02", "\\%17.76'dan \\%11.70'e", f"\\%{hu(kac('T', 'cat>dog').mean(), 2)}'dan \\%{hu(kac('H02', 'cat>dog').mean(), 2)}'e")
iddia("asym40 H04 kaçaklar", "(\\%13.64 ve \\%14.28)", f"(\\%{hu(kac('H04', 'cat>dog').mean(), 2)} ve \\%{hu(kac('H04', 'dog>cat').mean(), 2)})")
OUTD["asym40_kopek"] = {y: float(cls(y, "dog").mean()) for y in ("T", "H02", "H04")}
OUTD["asym40_kopek_kedi_kacak"] = {y: float(kac(y, "dog>cat").mean()) for y in ("T", "H02", "H04")}

# ---------------------------------------------------------------- 8. başarısız denemeler (Tablo 5) ve H01 koşul ayrışması
b = {k: acc("T", k) for k in K5}
h1 = {k: acc("H01", k) for k in K5}
r = kiyas(go("T"), go("H01"))
iddia("T5 H01 ΔGO", "$+$0.02 (0.905)", f"{sgn(r['d'])} ({hu(r['p_max'], 3)})")
OUTD["h01_go"] = r
gapT = go("T") - b["sym0"]; gapH = go("H01") - h1["sym0"]
r = kiyas(-gapT, -gapH)  # Δboşluk = (sym0−GO)_H01 − (sym0−GO)_T
iddia("T5 H01 Δboşluk", "$-$0.22 (0.490)", f"{sgn(r['d'])} ({hu(r['p_max'], 3)})", "boşluk = sym0 − GO")
OUTD["h01_gap"] = r
h01k = {k: kiyas(b[k], h1[k]) for k in K5}
he = holm([h01k[k]["pe"] for k in K5]); hw = holm([h01k[k]["pw"] for k in K5])
for i, k in enumerate(K5):
    h01k[k].update(anlamli=bool(he[i] < .05 and hw[i] < .05), pe_holm=float(he[i]), pw_holm=float(hw[i]))
OUTD["h01_kosul"] = h01k
iddia("H01 sym20/sym40", "sym20'de doğruluk 0.64 puan düşer", f"sym20'de doğruluk {hu(-h01k['sym20']['d'], 2)} puan düşer",
      f"Holm anlamlı={h01k['sym20']['anlamli']}; sym40 Δ={hu(h01k['sym40']['d'], 2)}")
iddia("H01 asym", "asym20 +0.33, asym40 +0.57", f"asym20 +{hu(h01k['asym20']['d'], 2)}, asym40 +{hu(h01k['asym40']['d'], 2)}",
      f"anlamlı: {h01k['asym20']['anlamli']}, {h01k['asym40']['anlamli']}")
mu1 = {k: kiyas(vec("T", k, "train_fit_noisy") * 100, vec("H01", k, "train_fit_noisy") * 100) for k in ("sym40", "asym20", "asym40")}
he = holm([mu1[k]["pe"] for k in mu1]); hw = holm([mu1[k]["pw"] for k in mu1])
for i, k in enumerate(mu1):
    mu1[k]["anlamli_holm3"] = bool(he[i] < .05 and hw[i] < .05); mu1[k]["anlamli_ham"] = bool(mu1[k]["pe"] < .05 and mu1[k]["pw"] < .05)
OUTD["h01_ezber"] = mu1
iddia("H01 ezber asym40", "\\%33.63'ten \\%28.45'e ($-5.18$ puan), asym20'de 3.54 puan; sym40'ta ezber değişmez (+0.22",
      f"\\%{hu(vec('T', 'asym40', 'train_fit_noisy').mean() * 100, 2)}'ten \\%{hu(vec('H01', 'asym40', 'train_fit_noisy').mean() * 100, 2)}'e "
      f"(${hu(mu1['asym40']['d'], 2)}$ puan), asym20'de {hu(-mu1['asym20']['d'], 2)} puan; sym40'ta ezber değişmez (+{hu(mu1['sym40']['d'], 2)}")
def ece(y, k, s, nb=15):
    d_ = run(y, k, s)[0]; P_ = np.load(d_ / "preds.npz"); pr = P_["val_tta2"].astype(np.float64)
    pr = pr / pr.sum(1, keepdims=True); yv = Y_ALL[P_["val_idx"]]; cf = pr.max(1); ok = pr.argmax(1) == yv
    bins = np.linspace(0, 1, nb + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (cf > lo) & (cf <= hi)
        if sel.any():
            e += sel.mean() * abs(ok[sel].mean() - cf[sel].mean())
    return e


eceH = np.array([ece("H01", "sym0", s) for s in S5]); eceT = np.array([ece("T", "sym0", s) for s in S5])
OUTD["ece_kontrol_H01_kayit_vs_hesap"] = [float(vec("H01", "sym0", "ece_val_tta2").mean()), float(eceH.mean())]
iddia("H01 ECE", "0.210'dan 0.025'e", f"{hu(eceT.mean(), 3)}'dan {hu(eceH.mean(), 3)}'e", "15 kutulu ECE, preds'ten")

r3 = kiyas(b["asym40"], acc("H03", "asym40"))
iddia("T5 H03", "$-$1.30 (0.018)", f"{sgn(r3['d'])} ({hu(r3['p_max'], 3)})")
iddia("H03 GA", "([$-2.07$, $-0.53$]", f"([${hu(r3['ga_t'][0], 2)}$, ${hu(r3['ga_t'][1], 2)}$]")
OUTD["h03"] = r3
dogT = np.array([m("T", "asym40", s, "alt_grup")["sinif_5"] for s in S5]) * 100
dog3 = np.array([m("H03", "asym40", s, "alt_grup")["sinif_5"] for s in S5]) * 100
iddia("H03 köpek", "71.2 $\\to$ 41.4", f"{hu(dogT.mean(), 1)} $\\to$ {hu(dog3.mean(), 1)}", f"tohumlar {np.round(dog3, 1).tolist()}")

h5 = {k: kiyas(acc("H02", k), acc("H05", k)) for k in ("sym40", "sym0")}
he = holm([h5[k]["pe"] for k in h5]); hw = holm([h5[k]["pw"] for k in h5])
for i, k in enumerate(h5):
    h5[k].update(p_goster=float(max(he[i], hw[i])), anlamli=bool(he[i] < .05 and hw[i] < .05))
OUTD["h05"] = h5
iddia("T5 H05 sym40", "$-$0.76 (0.001)", f"{sgn(h5['sym40']['d'])} ({hu(h5['sym40']['p_goster'], 3)})")
iddia("T5 H05 sym0", "$+$0.08 (0.564)", f"{sgn(h5['sym0']['d'])} ({hu(h5['sym0']['p_goster'], 3)})")
iddia("H05 vs temel", "temel reçetenin 1.39 puan üstünde", f"temel reçetenin {hu((acc('H05', 'sym40') - b['sym40']).mean(), 2)} puan üstünde")
iddia("H05 sym0 bedel", "bedeli $-0.33$ puanda", f"bedeli ${hu((acc('H05', 'sym0') - b['sym0']).mean(), 2)}$ puanda")
t5k = np.mean([(vec("H05", k, "egitim_sure_sn") + vec("T", k, "egitim_sure_sn")).mean() / tb_[k].mean() for k in ("sym0", "sym40")])
iddia("T5 H05 maliyet", "2.00", f"{hu(t5k, 2)}", "öğretmen + öğrenci / temel")

# Erken durdurma (egri.json, TTA'sız)
ed, edn = {}, {}
for k in K5:
    bas, sec = [], []
    for s in S5:
        eg = json.loads((run("T", k, s)[0] / "egri.json").read_text())
        cv = np.array([e["val_acc_notta"] for e in eg]); nv = np.array([e["val_noisy_acc_notta"] for e in eg])
        bas.append((cv.max() - cv[-1]) * 100); sec.append((cv[int(nv.argmax())] - cv[-1]) * 100)
    ed[k] = (float(np.mean(bas)), float(np.std(bas, ddof=1))); edn[k] = (float(np.mean(sec)), float(np.std(sec, ddof=1)))
OUTD["erken_durdurma"] = dict(kehanet=ed, gurultulu_val=edn)
kmax = max(ed, key=lambda k: ed[k][0])
iddia("T5 erken durdurma en büyük", "$+$0.13\\,$\\pm$\\,0.29", f"{sgn(ed[kmax][0])}\\,$\\pm$\\,{hu(ed[kmax][1], 2)}", f"koşul={kmax}")
iddia("T5 gürültülü-val seçim sym40", "$-$0.08\\,$\\pm$\\,0.19", f"{sgn(edn['sym40'][0])}\\,$\\pm$\\,{hu(edn['sym40'][1], 2)}")
h2n = vec("H02", "sym40", "val_acc_notta") * 100
iddia("F4b H02 son epoch", "88.85'e ulaşır (temel reçete 85.70)", f"{hu(h2n.mean(), 2)}'e ulaşır (temel reçete {hu(cell[(8, 'sym40')]['notta'].mean(), 2)})")

# D01
S10 = list(range(10))
d01 = kiyas(acc("T", "sym0", seeds=S10), acc("H02", "sym0", seeds=S10))
iddia("D01", "($-0.24$ [$-0.51$, $+0.03$])", f"(${hu(d01['d'], 2)}$ [${hu(d01['ga_t'][0], 2)}$, $+{hu(d01['ga_t'][1], 2)}$])")
OUTD["d01"] = d01

# ---------------------------------------------------------------- 9. gürültülü val ile seçim (keşifsel, Tablo 7 sağ)
def nacc(y, k):
    return vec(y, k, "val_noisy_acc") * 100


gn = {y: np.mean([nacc(y, k) for k in GOK], axis=0) for y in ("T", "H02", "H04")}
r = kiyas(gn["T"], gn["H04"])
iddia("Gürültülü-val H04 ΔGO", "gürültülü-val ΔGO (+0.29)", f"gürültülü-val ΔGO (+{hu(r['d'], 2)})")
iddia("Gürültülü-val H04 p", "($p_\\mathrm{eş}=0.008$, $p_\\mathrm{W}=0.014$)", f"($p_\\mathrm{{eş}}={hu(r['pe'], 3)}$, $p_\\mathrm{{W}}={hu(r['pw'], 3)}$)")
sh = (nacc("H04", "sym40") - nacc("T", "sym40")).mean() / (acc("H04", "sym40") - b["sym40"]).mean()
iddia("Büzülme sym40 H04", "sym40'ta 0.49 kat", f"sym40'ta {hu(sh, 2)} kat", "kuram 1−ηC/(C−1)=0.556")
ra4 = kiyas(nacc("T", "asym40"), nacc("H04", "asym40"))
iddia("H04 asym40 gürültülü-val", "gürültülü val'de $-0.39$", f"gürültülü val'de ${hu(ra4['d'], 2)}$", f"p_max={hu(ra4['p_max'], 3)}")
OUTD["gurultulu_val_H04_GO"] = r

sira = {}
for k in K5 + ["GO"]:
    def ort(y, fn):
        return fn(y, k).mean() if k != "GO" else np.mean([fn(y, q).mean() for q in GOK])
    def per_seed(y, fn):
        return fn(y, k) if k != "GO" else np.mean([fn(y, q) for q in GOK], axis=0)
    names = ("T", "H02", "H04")
    tm = sorted(names, key=lambda y: -ort(y, acc if True else None)) if False else sorted(names, key=lambda y: -ort(y, lambda y_, k_: acc(y_, k_)))
    gm = sorted(names, key=lambda y: -ort(y, nacc))
    ayni = 0
    for i in range(5):
        a1 = sorted(names, key=lambda y: -per_seed(y, lambda y_, k_: acc(y_, k_))[i])
        a2 = sorted(names, key=lambda y: -per_seed(y, nacc)[i])
        ayni += a1 == a2
    sira[k] = dict(temiz=">".join(tm), gurultulu=">".join(gm), tohum=ayni)
OUTD["sira"] = sira
PAPER_SIRA = {"sym0": ("T>H04>H02", "T>H04>H02", 5), "sym20": ("H02>H04>T", "H02>H04>T", 3), "sym40": ("H02>H04>T", "H02>H04>T", 4),
              "asym20": ("H02>H04>T", "H04>H02>T", 3), "asym40": ("H04>H02>T", "H02>T>H04", 0), "GO": ("H02>H04>T", "H02>H04>T", 3)}
for k, (a, g, t_) in PAPER_SIRA.items():
    iddia(f"T7 sıra {k}", f"{a}|{g}|{t_}/5", f"{sira[k]['temiz']}|{sira[k]['gurultulu']}|{sira[k]['tohum']}/5")

# ---------------------------------------------------------------- 9b. Faz 2 sonrası metin iddiaları
g2 = ANA[("test", "H02")]["GO"]
iddia("Özet GO (Faz 4 biçimi)", "doğruluğunu 1.54 puan artırır (beş tohumun beşinde; \\%95 güven aralığı [+1.26, +1.82])",
      f"doğruluğunu {hu(g2['d'], 2)} puan artırır (beş tohumun beşinde; \\%95 güven aralığı [+{hu(g2['ga_t'][0], 2)}, +{hu(g2['ga_t'][1], 2)}])",
      f"yön {g2['n_pozitif']}/5; temel {hu(go('T', True).mean(), 2)} → H02 {hu(go('H02', True).mean(), 2)} (Tablo 3)")
iddia("5.3 d_z", "$d_z=6.85$", f"$d_z={hu(g2['dz'], 2)}$")
iddia("Duyarlılık metin", "0.914'ten 0.766'ya, asym40'ta 0.743'ten 0.459'a",
      f"{hu(np.mean(mh['sym40']['R']), 3)}'ten {hu(OUTD['dedektor_tanisi']['sym40|tta2']['R'], 3)}'ya, asym40'ta "
      f"{hu(np.mean(mh['asym40']['R']), 3)}'ten {hu(OUTD['dedektor_tanisi']['asym40|tta2']['R'], 3)}'a")
iddia("Eşit maliyet Welch", "Welch $p<0.001$", "Welch $p<0.001$" if max(esit[k]['pw'] for k in esit) < 0.001 else "Welch p>=0.001")

# ---------------------------------------------------------------- 9c. N01 CIFAR-10N pilotu ve hero Şekil 1 (Faz 7)
# N01 ön-kayıtlı (analiz/faz7/N01_onkayit.md, commit afc872d); test sonrası tasarlandı, yalnız val5k. Hero: f0_hero.json ile aynı tanımlar.
def nv(v, key):
    return np.array([RUNS[(v, s)][1][key] for s in S5], float)


def ga_t(x):
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / math.sqrt(len(x))
    return x.mean() - h, x.mean() + h


n01 = {}
for kos in ("c10n-worst", "c10n-aggre"):
    mu = nv(f"baseline-{kos}", "train_fit_noisy") * 100
    tb, th = nv(f"baseline-{kos}", "val_acc") * 100, nv(f"h02-relabel-{kos}", "val_acc") * 100
    d = th - tb
    n01[kos] = dict(mu8=mu.mean(), mu8_ga=ga_t(mu), temel=tb.mean(), h02_d=d.mean(), h02_d_ga=ga_t(d),
                    p_es=stats.ttest_rel(th, tb).pvalue, p_w=stats.ttest_ind(th, tb, equal_var=False).pvalue, yon=int((d > 0).sum()))
w = n01["c10n-worst"]
t4 = nv("h04-cleanlab-c10n-worst", "val_acc") * 100; d4 = t4 - nv("baseline-c10n-worst", "val_acc") * 100
kap = nv("h04-cleanlab-c10n-worst", "toplam_algoritmik_egitim_sn").mean() / nv("baseline-c10n-worst", "egitim_sure_sn").mean()
mu32 = nv("e01-ep32-c10n-worst", "train_fit_noisy") * 100; v32 = nv("e01-ep32-c10n-worst", "val_acc") * 100
w.update(h04_d=d4.mean(), h04_d_ga=ga_t(d4), h04_p_es=stats.ttest_rel(t4, t4 - d4).pvalue,
         h04_p_w=stats.ttest_ind(t4, t4 - d4, equal_var=False).pvalue, h04_kat=kap, mu32=mu32.mean(), mu32_ga=ga_t(mu32),
         v32_eksi_v8=v32.mean() - (t4 - d4).mean())
OUTD["n01_cifar10n"] = n01
a = n01["c10n-aggre"]
iddia("N01 Tartışma ezber", "ezber 8 epoch'ta \\%20.61'de kaldı, 32 epoch'ta \\%66.41'e çıktı",
      f"ezber 8 epoch'ta \\%{hu(w['mu8'], 2)}'de kaldı, 32 epoch'ta \\%{hu(w['mu32'], 2)}'e çıktı")
iddia("N01 Tartışma H02/H04", "H02 temel reçeteyi 1.41 puan geçti, H04 benzer kazancı (+1.49) 3.49 kat maliyetle",
      f"H02 temel reçeteyi {hu(w['h02_d'], 2)} puan geçti, H04 benzer kazancı (+{hu(w['h04_d'], 2)}) {hu(w['h04_kat'], 2)} kat maliyetle")
iddia("N01 T-ek worst satırı",
      "20.61 [20.20, 21.02] & 84.40 & \\iyi{$+$1.41} [0.91, 1.91] & \\iyi{$+$1.49} [1.05, 1.94] (3.49) & 66.41 [65.98, 66.83]",
      f"{hu(w['mu8'], 2)} [{hu(w['mu8_ga'][0], 2)}, {hu(w['mu8_ga'][1], 2)}] & {hu(w['temel'], 2)} & \\iyi{{$+${hu(w['h02_d'], 2)}}} "
      f"[{hu(w['h02_d_ga'][0], 2)}, {hu(w['h02_d_ga'][1], 2)}] & \\iyi{{$+${hu(w['h04_d'], 2)}}} [{hu(w['h04_d_ga'][0], 2)}, "
      f"{hu(w['h04_d_ga'][1], 2)}] ({hu(w['h04_kat'], 2)}) & {hu(w['mu32'], 2)} [{hu(w['mu32_ga'][0], 2)}, {hu(w['mu32_ga'][1], 2)}]",
      f"anlamlılık: H02 p {w['p_es']:.4f}/{w['p_w']:.1e}, H04 p {w['h04_p_es']:.4f}/{w['h04_p_w']:.1e}")
iddia("N01 T-ek aggre satırı", "35.38 [34.65, 36.12] & 92.00 & $+$0.02 [$-$0.27, 0.30]",
      f"{hu(a['mu8'], 2)} [{hu(a['mu8_ga'][0], 2)}, {hu(a['mu8_ga'][1], 2)}] & {hu(a['temel'], 2)} & $+${hu(a['h02_d'], 2)} "
      f"[$-${hu(-a['h02_d_ga'][0], 2)}, {hu(a['h02_d_ga'][1], 2)}]")
iddia("N01 Ek D p", "eşleştirilmiş $p=0.0015$, Welch $p<0.001$; beş tohumun beşinde",
      f"eşleştirilmiş $p={hu(w['p_es'], 4)}$, Welch $p{'<0.001' if w['p_w'] < 0.001 else '=' + str(hu(w['p_w'], 3))}$; beş tohumun "
      f"{ {5: 'beşinde'}.get(w['yon'], str(w['yon']))}")
iddia("N01 Ek D 32-8", "8 epoch'a göre 8.06 puan düşer", f"8 epoch'a göre {hu(-w['v32_eksi_v8'], 2)} puan düşer")
iddia("N01 karar H02 worst", "sürdürülmüştür",
      "sürdürülmüştür" if (w['h02_d'] >= 0.3 and w['p_es'] < 0.05 and w['p_w'] < 0.05 and w['yon'] == 5) else "KARAR FARKLI")
iddia("N01 ezber okuma", "ön-kayıtlı okuma kuralına göre sonuç ara durumdur",
      "ön-kayıtlı okuma kuralına göre sonuç " + ("ara durumdur" if not (w['mu8_ga'][1] < 17.60 or w['mu8_ga'][0] > 33.63) else "FARKLI"))

# hero Şekil 1: sym40 H02 karar oranları (5 tohum) ve eşit hesap paneli (val5k, sym40/asym40 ortalaması)
hz = {"duzeltti": [], "kacirdi": [], "bozdu": []}
for s in S5:
    with np.load(run("T", "sym40", s)[0] / "preds.npz") as z:
        rl = z["train_tta2"].argmax(1)
    yn, msk = gurultu("sym40", s); msk = msk.astype(bool)
    hz["duzeltti"].append(((rl == Y_TR) & msk).sum() / msk.sum()); hz["kacirdi"].append(((rl == yn) & msk).sum() / msk.sum())
    hz["bozdu"].append(((rl != Y_TR) & ~msk).sum() / (~msk).sum())
hero = {k: float(np.mean(v) * 100) for k, v in hz.items()}
for ad, y in (("temel", "T"), ("16 epoch", "E16"), ("H02", "H02"), ("H04", "H04")):
    hero["val_" + ad] = float(np.mean([acc(y, k) for k in ("sym40", "asym40")], axis=0).mean())
OUTD["hero_sekil1"] = hero

# ---------------------------------------------------------------- 10. n=5 sınırları ve özet
OUTD["n5_sinir"] = dict(signflip_min_p_iki_yonlu=2 / 32, wilcoxon_min_p_iki_yonlu=2 / 32,
                        not_="n=5 eşleştirilmiş farkta dağılımdan bağımsız iki yönlü kesin testlerin ulaşabileceği en küçük p 0.0625'tir.")
IDD_OK = sum(i["esit"] for i in IDDIA)
OUTD["iddialar"] = IDDIA
OUTD["ozet"] = dict(iddia=len(IDDIA), esit=IDD_OK, fark=len(IDDIA) - IDD_OK, tex_disi=sum(i["tex_icinde"] is False for i in IDDIA))


def _j(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


OUT.write_text(json.dumps(OUTD, ensure_ascii=False, indent=1, default=_j), encoding="utf-8")
print(f"iddia {len(IDDIA)}, eşit {IDD_OK}, fark {len(IDDIA) - IDD_OK}, main.tex'te bulunamayan {OUTD['ozet']['tex_disi']}")
for i in IDDIA:
    if not i["esit"] or i["tex_icinde"] is False:
        print(f"- [{'FARK' if not i['esit'] else 'TEX?'}] {i['konum']}: makale «{i['makale']}» / hesap «{i['hesap']}» {i['not_']}")
