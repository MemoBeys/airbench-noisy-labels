#!/usr/bin/env python
"""K5 karar analizimod 3). CPU, yalnız mevcut koşumları okur; yeni arama/seçim yapmaz.

Girdi : sonuclar/leaderboard-birlesik.csv (val, seed 0-4 karar kümesi + D01), runs/*_<y>-<k>-test_s<S>/metrics.json
Çıktı : sonuclar/ana-sonuc.csv, sonuclar/ablasyon.csv, sonuclar/val-test-tutarlilik.csv,
        sonuclar/test-sinif-kirilim.csv, sonuclar/maliyet.csv ve stdout'a markdown tabloları (ana-sonuc.md için).
"""
import csv, glob, json, os, sys
import numpy as np
from scipy import stats

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(WS, "sonuclar")
KOS = ["sym0", "sym20", "sym40", "asym20", "asym40"]
GOK = ["sym20", "sym40", "asym20", "asym40"]
SEED = [0, 1, 2, 3, 4]
YON = ["baseline", "h02-relabel", "h04-cleanlab"]
KISA = {"baseline": "baseline", "h02-relabel": "H02", "h04-cleanlab": "H04", "h01-ls0": "H01",
        "h05-softrelabel": "H05", "h03-fwdT": "H03"}

# ---------- val ----------
B = list(csv.DictReader(open(os.path.join(S, "leaderboard-birlesik.csv"))))
val = {}      # (varyant,kosul) -> {seed: acc}   (karar kümesi s0-4)
val10 = {}    # sym0 n=10 (D01 dahil)
vrow = {}
for r in B:
    if r["kosul"] == "GO":
        continue
    v, k, s = r["varyant"], r["kosul"], int(r["seed"])
    a = float(r["val_acc"])
    if r["karar_kumesi"] == "karar(s0-4)":
        val.setdefault((v, k), {})[s] = a
        vrow[(v, k, s)] = r
    if k == "sym0":
        val10.setdefault((v, k), {})[s] = a

# ---------- test ----------
test, tmet = {}, {}
for y in YON:
    for k in KOS:
        for s in SEED:
            g = [d for d in glob.glob(os.path.join(WS, "runs", f"*_{y}-{k}-test_s{s}")) if "grup-" not in d]
            assert len(g) == 1, (y, k, s, g)          # test bir kez
            m = json.load(open(os.path.join(g[0], "metrics.json")))
            test.setdefault((y, k), {})[s] = m["test_acc"]
            tmet[(y, k, s)] = m


def go(d, v):
    return {s: np.mean([d[(v, k)][s] for k in GOK]) for s in SEED if all(s in d.get((v, k), {}) for k in GOK)}


def arr(dd, seeds=None):
    seeds = seeds or sorted(dd)
    return np.array([dd[s] for s in seeds])


def kiyas(a, b):
    """a, b: {seed: acc}. Δ = b − a (puan)."""
    sd = sorted(set(a) & set(b))
    x, y = arr(a, sd), arr(b, sd)
    d = (y - x) * 100
    n = len(d)
    pe = stats.ttest_rel(y, x).pvalue if n > 1 else np.nan
    pw = stats.ttest_ind(arr(b), arr(a), equal_var=False).pvalue
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return dict(n=n, a_ort=arr(a).mean(), a_std=arr(a).std(ddof=1), b_ort=arr(b).mean(), b_std=arr(b).std(ddof=1),
                d=d.mean(), d_std=d.std(ddof=1), ga_alt=d.mean() - h, ga_ust=d.mean() + h, pe=pe, pw=pw,
                ust=int((d > 0).sum()))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def boot(a, b, B=20000, rs=0):
    sd = sorted(set(a) & set(b))
    d = (arr(b, sd) - arr(a, sd)) * 100
    r = np.random.default_rng(rs)
    m = d[r.integers(0, len(d), (B, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


f = lambda x, n=2: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{n}f}"
fp = lambda p: "—" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")
fa = lambda m, s: f"{m:.4f} ± {s:.4f}"

# ---------- 1. ana sonuç ----------
rows = []
print("## T2 — Ana sonuç: val (seçim koşumları) ve test (bir kez), n=5, seed 0–4\n")
for kume, D in (("val", val), ("test", test)):
    D = dict(D)
    for y in YON:
        D[(y, "GO")] = go(D, y)
    for (a, b) in (("baseline", "h02-relabel"), ("baseline", "h04-cleanlab"), ("h02-relabel", "h04-cleanlab")):
        res = {k: kiyas(D[(a, k)], D[(b, k)]) for k in KOS + ["GO"]}
        he = holm([res[k]["pe"] for k in KOS])
        hw = holm([res[k]["pw"] for k in KOS])
        for i, k in enumerate(KOS + ["GO"]):
            r = res[k]
            bt = boot(D[(a, k)], D[(b, k)]) if k == "GO" else (np.nan, np.nan)
            rows.append(dict(kume=kume, ref=KISA[a], yontem=KISA[b], kosul=k, n=r["n"],
                             ref_ort=round(r["a_ort"], 5), ref_std=round(r["a_std"], 5),
                             yontem_ort=round(r["b_ort"], 5), yontem_std=round(r["b_std"], 5),
                             delta_puan=round(r["d"], 3), delta_std=round(r["d_std"], 3),
                             ga95_alt=round(r["ga_alt"], 3), ga95_ust=round(r["ga_ust"], 3),
                             boot95_alt=round(bt[0], 3), boot95_ust=round(bt[1], 3),
                             p_es=r["pe"], p_W=r["pw"],
                             p_es_holm5=he[i] if i < 5 else np.nan, p_W_holm5=hw[i] if i < 5 else np.nan,
                             ust_seed=r["ust"]))
# sym0 n=10 val (yalnız baseline/H02 için)
r10 = kiyas(val10[("baseline", "sym0")], val10[("h02-relabel", "sym0")])
rows.append(dict(kume="val_n10", ref="baseline", yontem="H02", kosul="sym0", n=r10["n"],
                 ref_ort=round(r10["a_ort"], 5), ref_std=round(r10["a_std"], 5), yontem_ort=round(r10["b_ort"], 5),
                 yontem_std=round(r10["b_std"], 5), delta_puan=round(r10["d"], 3), delta_std=round(r10["d_std"], 3),
                 ga95_alt=round(r10["ga_alt"], 3), ga95_ust=round(r10["ga_ust"], 3), boot95_alt=np.nan,
                 boot95_ust=np.nan, p_es=r10["pe"], p_W=r10["pw"], p_es_holm5=np.nan, p_W_holm5=np.nan,
                 ust_seed=r10["ust"]))
with open(os.path.join(S, "ana-sonuc.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

def R(kume, ref, yon, k):
    return [r for r in rows if r["kume"] == kume and r["ref"] == ref and r["yontem"] == yon and r["kosul"] == k][0]

# mutlak tablo
print("### T2a — Mutlak doğruluk (ort ± std, n=5)\n")
print("| koşul | baseline val | baseline test | H02 val | H02 test | H04 val | H04 test |")
print("|---|---|---|---|---|---|---|")
for k in KOS + ["GO"]:
    c = []
    for y in YON:
        for kume in ("val", "test"):
            ref = R(kume, "baseline", "H02" if y != "h04-cleanlab" else "H04", k)
            if y == "baseline":
                c.append(fa(ref["ref_ort"], ref["ref_std"]))
            else:
                c.append(fa(ref["yontem_ort"], ref["yontem_std"]))
    print(f"| {k} | " + " | ".join(c) + " |")
print()
for ref, yon, bas in (("baseline", "H02", "H02 − baseline"), ("baseline", "H04", "H04 − baseline"),
                      ("H02", "H04", "H04 − H02")):
    print(f"### T2 — {bas} (Δ puan; p_eş / p_W; Holm-5 düzeltilmiş p_eş / p_W; seed üstte)\n")
    print("| koşul | Δ val | p val (ham) | p val (Holm) | Δ test | %95 GA test (t) | p test (ham) | p test (Holm) | üstte val/test |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in KOS + ["GO"]:
        v, t = R("val", ref, yon, k), R("test", ref, yon, k)
        hv = "—" if k == "GO" else f"{fp(v['p_es_holm5'])} / {fp(v['p_W_holm5'])}"
        ht = "—" if k == "GO" else f"{fp(t['p_es_holm5'])} / {fp(t['p_W_holm5'])}"
        print(f"| {k} | {f(v['delta_puan'])} | {fp(v['p_es'])} / {fp(v['p_W'])} | {hv} | {f(t['delta_puan'])} | "
              f"[{f(t['ga95_alt'])}, {f(t['ga95_ust'])}] | {fp(t['p_es'])} / {fp(t['p_W'])} | {ht} | {v['ust_seed']}/{t['ust_seed']} |")
    g = R("test", ref, yon, "GO")
    print(f"\nGO test Δ bootstrap %95 (seed yeniden örnekleme, n=5, 20k): [{f(g['boot95_alt'])}, {f(g['boot95_ust'])}]\n")
print(f"sym0 val n=10 (D01): H02 − baseline {f(r10['d'])} ± {r10['d_std']:.2f}, GA [{f(r10['ga_alt'])}, {f(r10['ga_ust'])}], "
      f"p {fp(r10['pe'])} / {fp(r10['pw'])}\n")

# ---------- 3. val–test tutarlılığı ----------
tut = []
print("## Val–test tutarlılığı\n")
print("| yöntem | koşul | val ort (seçim koşumları) | test ort | test − val (puan) | test modellerinin kendi val'i | aynı model test − val (ort ± std) | Δ_test − Δ_val (vs baseline) |")
print("|---|---|---|---|---|---|---|---|")
for y in YON:
    for k in KOS + ["GO"]:
        if k == "GO":
            vv, tt = np.mean(list(go(val, y).values())), np.mean(list(go(test, y).values()))
            own = np.mean([np.mean([tmet[(y, kk, s)]["val_acc"] for kk in GOK]) for s in SEED])
            ds = [np.mean([tmet[(y, kk, s)]["test_acc"] - tmet[(y, kk, s)]["val_acc"] for kk in GOK]) for s in SEED]
        else:
            vv, tt = arr(val[(y, k)]).mean(), arr(test[(y, k)]).mean()
            own = np.mean([tmet[(y, k, s)]["val_acc"] for s in SEED])
            ds = [tmet[(y, k, s)]["test_acc"] - tmet[(y, k, s)]["val_acc"] for s in SEED]
        ds = np.array(ds) * 100
        if y == "baseline":
            dd = np.nan
        else:
            dd = R("test", "baseline", KISA[y], k)["delta_puan"] - R("val", "baseline", KISA[y], k)["delta_puan"]
        tut.append(dict(yontem=KISA[y], kosul=k, val_ort=round(vv, 5), test_ort=round(tt, 5),
                        test_eksi_val_puan=round((tt - vv) * 100, 3), testmodel_val_ort=round(own, 5),
                        aynimodel_test_eksi_val_ort=round(ds.mean(), 3), aynimodel_test_eksi_val_std=round(ds.std(ddof=1), 3),
                        delta_test_eksi_delta_val=round(dd, 3) if not np.isnan(dd) else ""))
        print(f"| {KISA[y]} | {k} | {vv:.4f} | {tt:.4f} | {f((tt-vv)*100)} | {own:.4f} | {f(ds.mean())} ± {ds.std(ddof=1):.2f} | {f(dd) if not np.isnan(dd) else '—'} |")
with open(os.path.join(S, "val-test-tutarlilik.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tut[0])); w.writeheader(); w.writerows(tut)
# test modellerinin kendi val'inde Δ (aynı modellerle val-Δ) — seçim yanlılığı ayrıştırması
print("\nTest modellerinin kendi val'inde GO Δ (aynı modeller): ", end="")
for y in ("h02-relabel", "h04-cleanlab"):
    dv = np.array([np.mean([tmet[(y, kk, s)]["val_acc"] - tmet[("baseline", kk, s)]["val_acc"] for kk in GOK]) for s in SEED]) * 100
    print(f"{KISA[y]} {f(dv.mean())} ± {dv.std(ddof=1):.2f};", end=" ")
print("\n")

# ---------- sınıf kırılımı (test) ----------
SN = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
KAC = ["truck>automobile", "bird>airplane", "deer>horse", "cat>dog", "dog>cat"]
sk = []
print("## Test sınıf kırılımı (asym; TTA2, n=5 ort)\n")
for k in ("asym20", "asym40", "sym40", "sym0"):
    print(f"### {k}\n")
    print("| ölçü | baseline | H02 | H04 | H02 − base | H04 − base |")
    print("|---|---|---|---|---|---|")
    olc = [(f"sınıf {c} {SN[c]}", lambda m, c=c: m["alt_grup"][f"test_sinif_{c}"]) for c in (2, 3, 4, 5, 9)]
    olc += [("diğer 5 sınıf ort", lambda m: np.mean([m["alt_grup"][f"test_sinif_{c}"] for c in (0, 1, 6, 7, 8)]))]
    olc += [(f"kaçak {p}", lambda m, p=p: m[f"test_kacak_{p}"]) for p in KAC]
    olc += [("kaçak ort5", lambda m: m["test_kacak_ort5"]), ("ECE test", lambda m: m["test_ece_tta2"])]
    for ad, fn in olc:
        v = {y: np.mean([fn(tmet[(y, k, s)]) for s in SEED]) for y in YON}
        sk.append(dict(kosul=k, olcu=ad, baseline=round(v["baseline"], 4), H02=round(v["h02-relabel"], 4),
                       H04=round(v["h04-cleanlab"], 4)))
        print(f"| {ad} | {v['baseline']:.3f} | {v['h02-relabel']:.3f} | {v['h04-cleanlab']:.3f} | "
              f"{f((v['h02-relabel']-v['baseline'])*100,1)} | {f((v['h04-cleanlab']-v['baseline'])*100,1)} |")
    print()
with open(os.path.join(S, "test-sinif-kirilim.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sk[0])); w.writeheader(); w.writerows(sk)

# ---------- maliyet ----------
mal = []
print("## Maliyet (val koşumları, n=5 ort; RTX 3050 Laptop)\n")
print("| yöntem | koşul | son eğitim s | toplam algoritmik eğitim s | × baseline | adım | test grubunda seed başı duvar s (2.+ seed) |")
print("|---|---|---|---|---|---|---|")
for y in ["baseline", "h01-ls0", "h02-relabel", "h05-softrelabel", "h03-fwdT", "h04-cleanlab"]:
    for k in KOS:
        rr = [vrow[(y, k, s)] for s in SEED if (y, k, s) in vrow]
        if not rr:
            continue
        es = np.mean([float(r["egitim_sure_sn"]) for r in rr])
        ta = np.mean([float(r["toplam_algoritmik_egitim_sn"]) for r in rr])
        tb = np.mean([float(vrow[("baseline", k, s)]["toplam_algoritmik_egitim_sn"]) for s in SEED])
        ad = np.mean([float(r["adim_sayisi"]) for r in rr])
        wd = (np.mean([tmet[(y, k, s)]["k5_seed_duvar_sn"] for s in SEED[1:]]) if (y, k, 0) in tmet else np.nan)
        mal.append(dict(yontem=KISA[y], kosul=k, son_egitim_sn=round(es, 2), toplam_alg_egitim_sn=round(ta, 2),
                        kat=round(ta / tb, 2), adim=round(ad, 1), test_seed_duvar_sn=round(wd, 1) if not np.isnan(wd) else ""))
        print(f"| {KISA[y]} | {k} | {es:.1f} | {ta:.1f} | {ta/tb:.2f}× | {ad:.0f} | {'—' if np.isnan(wd) else f'{wd:.1f}'} |")
with open(os.path.join(S, "maliyet.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(mal[0])); w.writeheader(); w.writerows(mal)

# ---------- 2. ablasyon ----------
def vk(a, b, k, d=val):
    if (a, k) not in d or (b, k) not in d:
        return None
    return kiyas(d[(a, k)], d[(b, k)])

def gok(a, b, d=val):
    try:
        return kiyas(go(d, a), go(d, b))
    except Exception:
        return None

abl = []
def ekle(deg, a, b, kosullar, karar, kaynak, tani=""):
    g, z = gok(a, b), vk(a, b, "sym0")
    gt = gok(a, b, test) if (a, "sym20") in test and (b, "sym20") in test else None
    zt = vk(a, b, "sym0", test) if (a, "sym0") in test and (b, "sym0") in test else None
    per = {k: vk(a, b, k) for k in KOS}
    g = g if g and g["n"] == 5 and all(per[k] for k in GOK) else None
    abl.append(dict(
        degisiklik=deg, ebeveyn=KISA[a], varyant=KISA[b], kosullar=kosullar,
        n=5,
        dGO_val=round(g["d"], 3) if g else "", p_es_GO_val=g["pe"] if g else "", p_W_GO_val=g["pw"] if g else "",
        dSym0_val=round(z["d"], 3) if z else "", p_es_sym0_val=z["pe"] if z else "", p_W_sym0_val=z["pw"] if z else "",
        kosul_bazli_val="; ".join(f"{k} {per[k]['d']:+.2f} (p {fp(per[k]['pe'])}/{fp(per[k]['pw'])})" for k in KOS if per[k]),
        dGO_test=round(gt["d"], 3) if gt else "", p_es_GO_test=gt["pe"] if gt else "", p_W_GO_test=gt["pw"] if gt else "",
        dSym0_test=round(zt["d"], 3) if zt else "", p_es_sym0_test=zt["pe"] if zt else "", p_W_sym0_test=zt["pw"] if zt else "",
        karar=karar, kaynak=kaynak, tani=tani))

ekle("Etiket yumuşatma 0.2 → 0 (rakibin LS'si kaldırılır)", "baseline", "h01-ls0", "5 koşul",
     "ÖLDÜR (kural 2: ΔGap +0.22 > −0.3; dayanıklılık LS'den değil kısa eğitimden)", "H01, tahlil-tur1 §2",
     "ΔGap +0.22 ± 0.22 (p .091/.49); ECE sym0 0.210→0.025")
ekle("+ 2-geçiş sert yeniden etiketleme (in-sample öğretmen argmax)", "baseline", "h02-relabel", "5 koşul",
     "İNCELE → koşullu ebeveyn; K5 eş-kazanan", "H02, tahlil-tur1 §2, D01",
     "sym0 n=10: −0.24 [−0.51,+0.03] p .074/.039; maliyet 2×")
ekle("Sert → yumuşak yeniden etiketleme (öğretmen TTA2 olasılığı hedef)", "h02-relabel", "h05-softrelabel",
     "yalnız sym0, sym40 (geçit)", "Kural: İNCELE; yazarlar futility kapanışı (GO ölçülmedi)", "H05, tahlil-tur2 §2",
     "B (vs baseline) sym0 −0.33, sym40 +1.39; ECE sym0 0.21→0.34")
ekle("[referans] yumuşak yeniden etiketleme baseline'a göre (B)", "baseline", "h05-softrelabel",
     "yalnız sym0, sym40", "Bilgi satırı (H05 TUT şartı: sym0 (B) ≥ −0.205 → erişilemedi)", "H05, tahlil-tur2 §2", "")
ekle("+ cleanlab K=4 OOS bayrakla-at + yeniden eğit", "baseline", "h04-cleanlab", "5 koşul",
     "TUT (kural 1); K5 eş-kazanan", "H04, tahlil-tur2 §2", "maliyet ≈3.4–3.8× algoritmik eğitim")
ekle("Müdahale: yeniden etiketle (H02) → at + OOS dedektör (H04)  [iki fark: müdahale + dedektör]", "h02-relabel",
     "h04-cleanlab", "5 koşul", "Ayrım yok (GO val n.s.); test −0.24 (p .016/.042, ikincil, ön-kayıtlı karar değil)",
     "tahlil-tur2 §3", "dedektör örtüşmesi sym %90–93 (Jaccard .83–.86), asym %76–77; kalan gürültü H04 1.4–3.6 puan daha düşük, veri/adım %8–40 az")
ekle("+ forward kayıp düzeltmesi (T̂ gürültülü veriden, Patrini)", "baseline", "h03-fwdT", "yalnız asym40 (geçit)",
     "ÖLDÜR (kural 0: geçit Δ≤0)", "H03, teshis-H03", "dog 0.712→0.414; cat↔dog takas marjı ≈0.06 nat (gerçek T ile de)")
# H03 asym40 değeri kosul_bazli'da; H05 sym40 de
# CPU tanı satırları (eğitimsiz; tahlil-tur2 §3.5, hata-analizi §3 — yeniden hesaplanmadı, kaynaktan)
for k, ins, oos in (("sym40", "P .973 / R .761 / kalan gürültü .139", "P .912 / R .914 / kalan .057"),
                    ("asym40", "P .856 / R .474 / kalan .118", "P .806 / R .743 / kalan .063")):
    abl.append(dict(degisiklik=f"[CPU tanı, eğitimsiz] cleanlab dedektörü in-sample → OOS K=4 ({k})", ebeveyn="in-sample",
                    varyant="OOS K=4", kosullar=k, n=5, dGO_val="", p_es_GO_val="", p_W_GO_val="", dSym0_val="",
                    p_es_sym0_val="", p_W_sym0_val="", kosul_bazli_val="", dGO_test="", p_es_GO_test="", p_W_GO_test="",
                    dSym0_test="", p_es_sym0_test="", p_W_sym0_test="",
                    karar="Eğitimli yarısı koşulmadı (bütçe); OOS katkısı budamada recall'da",
                    kaynak="tahlil-tur2 §3.5, hata-analizi §3", tani=f"in-sample {ins} → OOS {oos}"))
with open(os.path.join(S, "ablasyon.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(abl[0])); w.writeheader(); w.writerows(abl)
print("## Ablasyon (özet)\n")
for a in abl:
    print("-", a["degisiklik"], "|", a["dGO_val"], a["dSym0_val"], "|", a["kosul_bazli_val"], "| test", a["dGO_test"], a["dSym0_test"])
print("\nyazıldı: ana-sonuc.csv ablasyon.csv val-test-tutarlilik.csv test-sinif-kirilim.csv maliyet.csv")
