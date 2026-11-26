#!/usr/bin/env python3
"""Hero Şekil (tasarım A, kullanıcı kararı 2026-11-26). Kullanım: python3 f0_hero.py tr|en → figures/f0_hero_<dil>.pdf/.png
Veri: figures/data/f0_hero.json (analiz/faz7/hero_veri.py, ham koşumlardan) ve f5_ozet.dat (ezber μ); karolar: sym40 tohum 0,
her H02 kategorisinin sabit tohumla rastgele çekilmiş İLK karosu (Şekil 5 protokolü). Vurgu rengi yalnız H02.
Eşit hesap paneli val5k'dır (16 epoch yalnız val5k'da, test sonrası koşuldu); test sonuçları Tablo 3'te."""
import csv, json, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
DIL = sys.argv[1]; assert DIL in ("tr", "en")
F = Path(__file__).resolve().parents[1]
H = json.loads((F / "data/f0_hero.json").read_text())
def hu(x, d=2): return str(Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))
def yz(x, d): return f"%{hu(x, d)}" if DIL == "tr" else f"{hu(x, d)}%"
T = lambda tr, en: tr if DIL == "tr" else en
VURGU = (0/255, 84/255, 159/255); KOYU = (0.30, 0.30, 0.30); GRI = (0.55, 0.55, 0.55); ACIK = (0.70, 0.70, 0.70)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
ez = [r for r in csv.DictReader(l for l in open(F / "data/f5_ozet.dat", encoding="utf-8") if not l.startswith("#"))]
mu = {r["epoch"]: r["ez_ort"] for r in ez if r["kosul"] == "sym40"}
SEC = list(csv.DictReader(open(F / "data/nitel/nitel_secim.csv")))
SINIF = {"airplane": "uçak", "automobile": "otomobil", "bird": "kuş", "cat": "kedi", "deer": "geyik", "dog": "köpek",
         "frog": "kurbağa", "horse": "at", "ship": "gemi", "truck": "kamyon"}
sn = lambda c: SINIF[c] if DIL == "tr" else c

fig = plt.figure(figsize=(7.2, 3.15), dpi=300)
ax0 = fig.add_axes([0.01, 0.42, 0.55, 0.53]); ax0.axis("off"); ax0.set_xlim(0, 3); ax0.set_ylim(0, 1)
ADIM = [(T("1. Eğit", "1. Train"), T("gürültülü etiketler\n8 epoch (airbench94)", "noisy labels\n8 epochs (airbench94)")),
        (T("2. Yeniden etiketle", "2. Relabel"), T("öğretmenin örneklem-içi\nargmax tahmini", "teacher's in-sample\nargmax prediction")),
        (T("3. Baştan eğit", "3. Retrain"), T("yeni etiketler\n8 epoch", "new labels\n8 epochs"))]
for i, (b, a) in enumerate(ADIM):
    ax0.add_patch(FancyBboxPatch((i + 0.06, 0.25), 0.82, 0.55, boxstyle="round,pad=0.02",
                                 fc=(0.93, 0.95, 0.98) if i == 1 else (0.95, 0.95, 0.95), ec=VURGU if i == 1 else ACIK, lw=1.2))
    ax0.text(i + 0.47, 0.64, b, ha="center", fontsize=7.8, fontweight="bold", color=VURGU if i == 1 else KOYU)
    ax0.text(i + 0.47, 0.38, a, ha="center", fontsize=6.6, color=KOYU)
    if i < 2: ax0.add_patch(FancyArrowPatch((i + 0.9, 0.52), (i + 1.04, 0.52), arrowstyle="-|>", mutation_scale=9, color=KOYU))
ax0.text(0.06, 0.03, T(f"8 epoch'ta sym40 gürültülü etiketlerin {yz(mu['8'], 2)}'i ezberlenir\n"
                       f"(32 epoch: {yz(mu['32'], 2)}; test sonrası, yalnız val taraması)",
                       f"At 8 epochs, {yz(mu['8'], 2)} of sym40 noisy labels are memorized\n"
                       f"(32 epochs: {yz(mu['32'], 2)}; post-test, validation-only sweep)"), fontsize=7.2, color=KOYU)
O = H["oranlar"]
KAR = [("h02_duzeltti", T("düzeltti", "corrected"), T("gürültülülerin", "of noisy labels"), O["duzeltti"]),
       ("h02_atladi", T("kaçırdı", "missed"), T("gürültülülerin", "of noisy labels"), O["kacirdi"]),
       ("h02_bozdu", T("bozdu", "corrupted"), T("temizlerin", "of clean labels"), O["bozdu"])]
for i, (kat, ad, taban, oran) in enumerate(KAR):
    r = next(x for x in SEC if x["kosul"] == "sym40" and x["kategori"] == kat and x["sira"] == "0")
    a = fig.add_axes([0.05 + i * 0.155, 0.045, 0.10, 0.22]); a.imshow(mpimg.imread(F / r["karo"])); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(True); s.set_color(VURGU if kat == "h02_duzeltti" else ACIK); s.set_linewidth(1.6)
    a.set_title(T(f"verilen: {sn(r['gurultulu_ad'])}\nH02: {sn(r['h02_yeni_ad'])}", f"given: {r['gurultulu_ad']}\nH02: {r['h02_yeni_ad']}"), fontsize=6.8)
    a.set_xlabel(T(f"{ad}\n({taban} {yz(100 * oran, 1)}'i)", f"{ad}\n({yz(100 * oran, 1)} {taban})"), fontsize=6.6)
fig.text(0.05, -0.115, T("Oranlar: sym40, 5 tohum ortalaması; görüntüler tohum 0'da rastgele çekilen ilk örnek.",
                        "Rates: sym40, mean of 5 seeds; images: first random draw, seed 0."), fontsize=6.2, color=GRI)
# eşit hesap paneli (val5k)
E = H["esit"]; ax = fig.add_axes([0.655, 0.17, 0.33, 0.70])
STIL = {"temel": (KOYU, "o", -0.0, T("temel reçete", "baseline")), "16 epoch": (GRI, "s", -0.09, T("16 epoch\n(keşifsel)", "16 epochs\n(exploratory)")),
        "H02": (VURGU, "o", 0.09, T("H02", "H02")), "H04": (ACIK, "^", 0.0, T("H04: OOS CL", "H04: OOS CL"))}
for k, (c, m, dx, ad) in STIL.items():
    v = E[k]; x = v["kat"] + dx; h02 = k == "H02"
    ax.errorbar(x, v["ort"], yerr=v["ga"], fmt=m, ms=7 if h02 else 5.5, color=c, ecolor=c, elinewidth=1.4, capsize=2.5,
                mfc=c if k != "16 epoch" else "white", zorder=3)
    off = {"temel": (7, -3), "16 epoch": (-8, -3), "H02": (7, -3), "H04": (0, -10)}[k]
    ax.annotate(f"{ad}\n{hu(v['ort'])}", (x, v["ort"]), xytext=off, textcoords="offset points", fontsize=7.4, color=c,
                ha="right" if k == "16 epoch" else ("center" if k == "H04" else "left"), fontweight="bold" if h02 else "normal", va="top" if k == "H04" else "center")
ax.set_xlim(0.6, 4.2); ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["1×", "2×", "3×", "4×"])
ax.set_xlabel(T("göreli eğitim hesabı", "relative training compute"))
ax.set_ylabel(T("val5k doğruluğu [%] (±%95 GA)", "val5k accuracy [%] (±95% CI)"))
ax.set_title(T("Eşit hesapta: sym40/asym40 ort. (n=5)", "Equal compute: sym40/asym40 mean (n=5)"), fontsize=8.5, loc="left")
for uz in ("pdf", "png"): fig.savefig(F / f"f0_hero_{DIL}.{uz}", bbox_inches="tight")
print("yazıldı:", F / f"f0_hero_{DIL}.pdf")
