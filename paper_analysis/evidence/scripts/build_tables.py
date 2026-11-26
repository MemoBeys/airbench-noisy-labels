#!/usr/bin/env python3
"""Makale tabloları — YALNIZ evidence/evidence.json kayıtlarından (o defter ham koşumlardan build_evidence.py ile üretilir).

Çıktılar (paper/main.tex'teki tablo ortamlarıyla birebir; denetim: evidence/scripts/tablo_karsilastir.py):
  t1_replikasyon (tab:replikasyon), t2_ana_sonuc (tab:ana), t3_ablasyon (tab:ablasyon), t4_muhasebe (tab:muhasebe),
  t5_basarisiz (tab:basarisiz), t6_epoch_tarama (tab:epoch), t7_ogretmen (tab:ogretmen),
  ta_ek_tur (tab:ek-tur, Ek A), td_ek_cifarn (tab:ek-cifarn, Ek D). Ek B tabloları: analiz/ek_tamamlayici.py.
Kanıt izleri (hangi hücre hangi kayıttan): evidence/tables/kanit_izleri.json (tablo .tex'leri yorum taşımaz ki
main.tex ile boşluk dışında birebir karşılaştırılabilsin).

Kurallar:
  * Yuvarlama: makalenin kuralı half-up (eşitlikte sıfırdan uzağa), kayan nokta artığı 9 ondalıkta temizlenir
    (figures/scripts/_ortak.py::hu, analiz/stats_audit.py::hu ile aynı). Yuvarlanacak değer daima yuvarlanmamış alandan
    (ort_tam, std_tam, deger_tam, se_welch_tam) okunur; defterin 3–4 ondalıklı alanlarından yeniden yuvarlama yapılmaz.
  * Renk (kalite-kurallari.md S8): her sütun metrik yönünü taşır (yon="yuksek"|"dusuk"); \\iyi{}/\\kotu{} yön ve
    anlamlılıktan KODLA atanır; referans satırı nötr.
  * Başlık/dipnot METİNLERİ main.tex'teki son hâlleriyle sabittir; içlerindeki ölçülmüş sayılar defterden biçimlenir.

Çalıştır: python3 evidence/scripts/build_tables.py
"""
import json
import os
from decimal import Decimal, ROUND_HALF_UP

M = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # paper_analysis/
EV = json.load(open(f"{M}/evidence/evidence.json"))
K = {k["id"]: k for k in EV["kayitlar"]}
TD = f"{M}/evidence/tables"
os.makedirs(TD, exist_ok=True)
KOS = ["sym0", "sym20", "sym40", "asym20", "asym40"]
IZ = {}  # tablo → [(satır, [kanıt id'leri])]


def E(i):
    k = K[i]
    assert k.get("durum", "gecerli") == "gecerli", i
    return k


def hu(x, d=2):
    """Half-up; kayan nokta artığı 9 ondalıkta temizlenir."""
    return str(Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def ort(i):
    return E(i)["ort_tam"]


def std(i):
    return E(i)["std_tam"]


def dt(i):
    """Kıyas/türetilmiş kaydın yuvarlanmamış değeri."""
    return E(i)["deger_tam"]


def binlik(x):
    return f"{int(Decimal(hu(x, 0))):,}".replace(",", "\\,")


def sg(x, n=2):
    s = hu(x, n)
    return "$-$" + s[1:] if s.startswith("-") else "$+$" + s


def ng(x, n=2):
    return hu(x, n).replace("-", "$-$")


def ga(a, n=2):
    return f"[{ng(a[0], n)}, {ng(a[1], n)}]"


def pm(i, n=2):
    return f"{hu(ort(i), n)}\\,$\\pm$\\,{hu(std(i), n)}"


def pf(p):
    return "$<$0.001" if p < 1e-3 else hu(p, 3)


def renk(metin, delta, anlamli, yon):
    """S8: yön + anlamlılık → makro. anlamsız/sıfır → nötr."""
    if not anlamli or delta == 0:
        return metin
    iyi = (delta > 0) if yon == "yuksek" else (delta < 0)
    return f"\\iyi{{{metin}}}" if iyi else f"\\kotu{{{metin}}}"


def p_goster(c):
    """Koşul satırı: Holm-5 düzeltilmiş (eşleştirilmiş, Welch) p'lerin büyüğü; GO/tek kıyas: düzeltmesiz büyüğü."""
    if c.get("p_es_holm5") is not None:
        return max(c["p_es_holm5"], c["p_W_holm5"])
    return max(c["p_es"], c["p_W"])


def anl(c):
    if c.get("p_es_holm5") is not None:
        return c["p_es_holm5"] < .05 and c["p_W_holm5"] < .05
    return c["p_es"] < .05 and c["p_W"] < .05


def holm(ps):
    """Holm adım-aşağı düzeltmesi (Kurulum §İstatistik). ps: {anahtar: p} → {anahtar: p_holm}."""
    sira_ = sorted(ps, key=lambda k: ps[k])
    m, out, onceki = len(ps), {}, 0.0
    for r, k in enumerate(sira_):
        onceki = max(onceki, min(1.0, (m - r) * ps[k]))
        out[k] = onceki
    return out


# KURULUM KONVANSİYONU (tek yer): fark eşleştirilmiş t VE Welch t ile sınanır, anlamlı = ikisi de p<0.05.
# GO (birincil uç nokta) düzeltmesiz; koşul satırları hipotezin ölçüldüğü koşullar ailesinde Holm (H01/H02/H04: Holm-5,
# H05: Holm-2); tek koşullu H03 ve tek ölçüm D01 düzeltmesiz.


def iz(tablo, satir, ids):
    IZ.setdefault(tablo, []).append(dict(satir=satir, kanit=list(ids)))


def yaz(ad, govde):
    open(f"{TD}/{ad}.tex", "w").write(govde)
    print("yazıldı:", f"{TD}/{ad}.tex")


ACIK = "\\begin{table}[!htbp]\n\\centering\\small\\setlength{\\tabcolsep}{3pt}\n"
KAPA = "\\end{table}\n"
ADIM_TEMEL = E("R-VAL-baseline-sym40-s0-adim_sayisi")["deger"]
assert all(E(f"R-VAL-baseline-{k}-s{s}-adim_sayisi")["deger"] == ADIM_TEMEL for k in KOS for s in range(5))

# =========================================================== T1 replikasyon
L1, L2, L3, L4, L5, L7 = (E(f"L-00{i}") for i in (1, 2, 3, 4, 5, 7))
RA, RN = "A-REP-baseline-rep50k-rep_acc", "A-REP-baseline-rep50k-rep_acc_notta"
SV, ST = "A-VAL-baseline-sym0-acc", "A-TEST-baseline-sym0-acc"
iz("t1", "README", ["L-001", "L-002"]); iz("t1", "makale", ["L-001", "L-003", "L-004", "L-005"])
iz("t1", "bu çalışma", [RA, RN]); iz("t1", "iç çıpa", [SV, ST]); iz("t1", "dipnot", ["L-003", "L-004", "L-007"])
t = ACIK + (
    "\\caption{airbench94 replikasyonu: resmî 50k$\\to$test10k protokolü, TTA2 ve TTA'sız doğruluk. "
    "Literatür satırları aynı koşulda üretilmemiştir; renk kodlaması uygulanmaz.}\\label{tab:replikasyon}\n"
    "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X l c c c@{}}\n\\toprule\n"
    "Kaynak & Donanım & $n$ & TTA2 [\\%] & TTA'sız [\\%] \\\\\n\\midrule\n"
    f"airbench94\\_muon (README)~\\cite{{jordan_2024_airbenchrepo}}$^{{a}}$ & A100 & {L2['deger']} & "
    f"{hu(L1['deger'])} & -- \\\\\n"
    f"airbench94 (makalenin 4.~tablosu)~\\cite{{jordan_2024_airbench}}$^{{a}}$ & A100 & {binlik(L4['deger'])} & "
    f"{hu(L1['deger'])}\\,$\\pm$\\,{hu(L3['deger'], 3)} & {hu(L5['deger'])} \\\\\n"
    f"Bu çalışma: airbench94\\_muon, değiştirilmemiş & RTX 3050 & {E(RA)['n']} & {pm(RA)} & {pm(RN)} \\\\\n"
    "\\midrule\n"
    f"İç çıpa, sym0: 45k$\\to$val5k$^{{b}}$ & RTX 3050 & {E(SV)['n']} & {pm(SV)} & -- \\\\\n"
    f"İç çıpa, sym0: 45k$\\to$test10k$^{{b}}$ & RTX 3050 & {E(ST)['n']} & {pm(ST)} & -- \\\\\n"
    "\\botrule\n\\end{tabularx}\n"
    f"\\footnotetext{{$^{{a}}$Literatürden alınmıştır. airbench94\\_muon için std bildirilmemiştir; $\\pm${hu(L3['deger'], 3)} "
    f"vekili aynı mimarinin TTA'lı yapılandırmasına (makalenin 4.~tablosu, $n={binlik(L4['deger'])}$) aittir. "
    f"Replikasyon toleransı $\\pm${hu(L7['deger'])} puandır (2$\\times$vekil std). $^{{b}}$Gürültü deneylerinin temiz "
    f"referansı; protokol farklıdır (45k eğitim, {ADIM_TEMEL} adım). Bizim donanım: RTX 3050 Laptop 4\\,GB.}}\n"
) + KAPA
assert abs(L7["deger"] - 2 * L3["deger"]) < 0.005
yaz("t1_replikasyon", t)

# =========================================================== T2 ana sonuç
SUT = [("H02", "yuksek"), ("H04", "yuksek")]  # doğruluk: yüksek iyi
satirlar = []
for kume, baslik in (("VAL", "Val5k (temiz etiket; yöntem seçimi bu kümede yapıldı)"),
                     ("TEST", "Test10k (kilitli; bir kez değerlendirildi)")):
    satirlar.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{baslik}}}}} \\\\")
    for k in KOS + ["GO"]:
        if k == "GO":
            satirlar.append("\\cmidrule(l){1-8}")
        ids = [f"A-{kume}-baseline-{k}-acc"]
        hucre = [k, pm(f"A-{kume}-baseline-{k}-acc")]
        for y, yon in SUT:
            cid = f"C-{kume}-{y}vbaseline-{k}"
            c = E(cid)
            a = anl(c)
            ids += [f"A-{kume}-{y}-{k}-acc", cid]
            hucre += [renk(pm(f"A-{kume}-{y}-{k}-acc"), dt(cid), a, yon), renk(sg(dt(cid)), dt(cid), a, yon), pf(p_goster(c))]
        iz("t2", f"{kume} {k}", ids)
        satirlar.append(" & ".join(hucre) + " \\\\")
    if kume == "VAL":
        satirlar.append("\\midrule")
t = ACIK + (
    "\\caption{Temiz doğruluk [\\%] (ort.~$\\pm$~std, $n=5$ tohum) ve temel reçeteye göre fark $\\Delta$ [puan]. "
    "\\iyi{Mavi kalın}/\\kotu{kırmızı eğik} = anlamlı iyi/kötü; düz = anlamsız.}\\label{tab:ana}\n"
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccc@{}}\n\\toprule\n"
    " & Temel reçete & \\multicolumn{3}{c}{H02 (sert öz-yeniden etiketleme)} & \\multicolumn{3}{c}{H04 (OOS CL ile temizleme)} \\\\\n"
    "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
    "Koşul & Doğr. [\\%] & Doğr. [\\%] & $\\Delta$ & $p$ & Doğr. [\\%] & $\\Delta$ & $p$ \\\\\n\\midrule\n"
    + "\n".join(satirlar) + "\n\\botrule\n\\end{tabular*}\n"
    "\\footnotetext{$p$: eşleştirilmiş $t$ ve Welch $t$ değerlerinin büyüğü; koşul satırlarında Holm-5 (hipotezin beş koşulu) "
    "düzeltmeli, GO (birincil uç nokta) düzeltmesiz. Anlamlı = iki test de $p<0.05$ (sürdürme kararı da bunu arar); "
    "$<$0.001 değerleri $t$ testlerinin normallik varsayımına dayanır (Bölüm~\\ref{sec:kurulum}). $\\Delta$ yuvarlanmamış "
    "ortalamalardan hesaplanmıştır. sym0 = temiz veri. GO: sym20, sym40, asym20, asym40'ın tohum başına ortalaması. "
    "Val ve test modelleri bağımsız eğitimlerdir.}\n"
) + KAPA
yaz("t2_ana_sonuc", t)


# =========================================================== T3 ablasyon
def dcell(cid, yon="yuksek", p_ile=True, p_holm=None, deger=None):
    """Δ hücresi. Anlamlılık Kurulum konvansiyonuyla: Holm-5 alanı olan koşul kaydı → anl() (Holm-5);
    p_holm verilirse (ör. H05 Holm-2: (p_es_h, p_W_h)) o; yoksa düzeltmesiz (GO, tek koşul, tek ölçüm)."""
    c = E(cid)
    d = dt(cid) if deger is None else deger
    if p_holm is not None:
        a, p = p_holm[0] < .05 and p_holm[1] < .05, max(p_holm)
    else:
        a, p = anl(c), p_goster(c)
    if not p_ile:
        return renk(sg(d), d, a, yon)
    return renk(f"{sg(d)} ({pf(p)})", d, a, yon)


rows = [
    ("+ sert öz-yeniden etiketleme: bir etiketleme adımı, iki eğitim koşusu (H02)", "temel",
     "C-VAL-H02vbaseline-GO", "C-TEST-H02vbaseline-GO", "C-VAL-H02vbaseline-sym0", "C-TEST-H02vbaseline-sym0",
     "MAL-HAM-H02-GO-kat"),
    ("+ $K=4$ OOS CL ile işaretle-at ve yeniden eğit (H04)", "temel",
     "C-VAL-H04vbaseline-GO", "C-TEST-H04vbaseline-GO", "C-VAL-H04vbaseline-sym0", "C-TEST-H04vbaseline-sym0",
     "MAL-HAM-H04-GO-kat"),
    ("Yeniden etiketle $\\to$ at ve örneklem-içi $\\to$ OOS dedektör (H04)$^{a}$", "H02",
     "C-VAL-H04vH02-GO", "C-TEST-H04vH02-GO", "C-VAL-H04vH02-sym0", "C-TEST-H04vH02-sym0", "MAL-HAM-H04-GO-kat"),
    ("H02, temiz veri bedeli, $n=10$ tohum (D01)$^{b}$", "temel", None, None, "C-VAL10-H02vbaseline-sym0", None,
     "MAL-HAM-H02-GO-kat"),
]
sat = []
for ad, eb, v, tt, s0v, s0t, mal in rows:
    iz("t3", ad, [x for x in (v, tt, s0v, s0t, mal) if x])
    hc = [ad, eb] + [dcell(x, p_ile=False) if x else "--" for x in (v, tt, s0v, s0t)] + [hu(dt(mal))]
    sat.append(" & ".join(hc) + " \\\\")
t = ACIK + (
    "\\caption{Ablasyon: ebeveyne göre doğruluk farkı $\\Delta$ [puan] ve maliyet (temel reçete eğitiminin katı). "
    "\\iyi{Mavi kalın}/\\kotu{kırmızı eğik} = anlamlı iyi/kötü.}\\label{tab:ablasyon}\n"
    "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X l c c c c c@{}}\n\\toprule\n"
    " & & \\multicolumn{2}{c}{$\\Delta$GO} & \\multicolumn{2}{c}{$\\Delta$sym0} & \\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
    "Değişiklik & Ebeveyn & Val & Test & Val & Test & Maliyet [$\\times$] \\\\\n\\midrule\n"
    + "\n".join(sat) + "\n\\botrule\n\\end{tabularx}\n"
    "\\footnotetext{Anlamlı = eşleştirilmiş ve Welch $t$ ikisi de $p<0.05$; $\\Delta$GO düzeltmesiz (birincil uç nokta), "
    "$\\Delta$sym0 Holm-5 (hipotezin beş koşulu), D01 tek ölçüm, düzeltmesiz. "
    "Maliyet: 4 gürültülü koşulda algoritmik eğitim süresinin temel reçeteye oranı (ortalama). "
    "$^{a}$İki fark birlikte değişir; tek değişkenli ayrım yapılmadı. "
    "$^{b}$Tohum 0--9; diğer satırlar tohum 0--4.}\n"
) + KAPA
yaz("t3_ablasyon", t)


# =========================================================== T4 eğitim kümesi muhasebesi
def kalan_hucre(i, giris_id):
    """Kalan gürültü (yon=dusuk) girişe göre: renk yalnız 5/5 tohumda aynı yöndeyse; karışık yönde nötr."""
    v, g = ort(i), ort(giris_id)
    farklar = [x - y for x, y in zip(E(i)["seed_degerleri_tam"], E(giris_id)["seed_degerleri_tam"])]
    tutarli = len(farklar) == 5 and (all(f < 0 for f in farklar) or all(f > 0 for f in farklar))
    return renk(hu(v), v - g, tutarli, "dusuk")


sat = []
for k in KOS:
    gid = f"A-VAL-baseline-{k}-egitim_gercek_gurultu_orani"
    ids = [gid, f"A-VAL-H02-{k}-relabel_degisen_oran", f"A-VAL-H02-{k}-relabel_gercek_gurultu_orani",
           f"A-VAL-H04-{k}-cl_bayrak_orani", f"A-VAL-H04-{k}-kalan_gercek_gurultu_orani", f"A-VAL-H04-{k}-n_kalan",
           f"A-VAL-H04-{k}-adim_sayisi"]
    pr = ["--", "--"]
    if k != "sym0":
        ids += [f"A-VAL-H04-{k}-cl_precision", f"A-VAL-H04-{k}-cl_recall"]
        pr = [hu(ort(f"A-VAL-H04-{k}-cl_precision") / 100, 3), hu(ort(f"A-VAL-H04-{k}-cl_recall") / 100, 3)]
    iz("t4", k, ids)
    sat.append(" & ".join([k, hu(ort(gid)), hu(ort(f"A-VAL-H02-{k}-relabel_degisen_oran")),
                           kalan_hucre(f"A-VAL-H02-{k}-relabel_gercek_gurultu_orani", gid),
                           hu(ort(f"A-VAL-H04-{k}-cl_bayrak_orani"))] + pr +
                          [kalan_hucre(f"A-VAL-H04-{k}-kalan_gercek_gurultu_orani", gid),
                           binlik(ort(f"A-VAL-H04-{k}-n_kalan")), hu(ort(f"A-VAL-H04-{k}-adim_sayisi"), 0)]) + " \\\\")
# dedektör tanısı (eğitimsiz): aynı cleanlab filtresi, baseline öğretmeninin örneklem-içi TTA2 olasılıkları (TANI-*)
sat.append("\\midrule")
sat.append("\\multicolumn{10}{@{}l}{\\textit{Dedektör tanısı: aynı filtre, örneklem-içi TTA2 olasılıkları (eğitimsiz, renksiz)$^{a}$}} \\\\")
for k in ("sym40", "asym40"):
    gid = f"A-VAL-baseline-{k}-egitim_gercek_gurultu_orani"
    tid = [f"TANI-{k}-insample_tta2-{f}" for f in ("precision", "recall", "kalan_gurultu")]
    iz("t4", f"tanı {k}", [gid] + tid)
    sat.append(" & ".join([k, hu(ort(gid)), "--", "--", "--", hu(ort(tid[0]), 3), hu(ort(tid[1]), 3), hu(ort(tid[2])),
                           "--", "--"]) + " \\\\")
t = ACIK + (
    "\\caption{Son eğitim kümesinin muhasebesi (train45k, val koşumları, 5 tohum ort.; oranlar [\\%]). "
    "Renk: kalan gürültü girişe göre \\iyi{düşük}/\\kotu{yüksek} (5/5 tohumda); tanı satırları renksiz.}\\label{tab:muhasebe}\n"
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccccc@{}}\n\\toprule\n"
    " & Giriş & \\multicolumn{2}{c}{H02} & \\multicolumn{6}{c}{H04} \\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(l){5-10}\n"
    "Koşul & gürültü & değişen & kalan & atılan & $P$ & $R$ & kalan & $n_\\mathrm{kalan}$ & adım \\\\\n\\midrule\n"
    + "\n".join(sat) + "\n\\botrule\n\\end{tabular*}\n"
    "\\footnotetext{Değişen: H02'nin etiketini değiştirdiği örnek oranı; kalan: son eğitim kümesinde gerçek etiketten "
    "farklı etiket oranı; $P$/$R$: cleanlab bayraklarının gerçek gürültüye göre kesinlik/duyarlılığı (sym0'da "
    f"tanımsız). Temel reçete {ADIM_TEMEL} adım eğitir. Temiz etiket yalnız değerlendiricide okunur. "
    "$^{a}$Eğitimli karşılığı koşulmadı; OOS satırlarıyla kıyas içindir.}\n"
) + KAPA
yaz("t4_muhasebe", t)

# =========================================================== T5 başarısız denemeler
mal = {y: dt(f"MAL-HAM-{y}-{k}-kat") for y, k in (("H01", "sym40"), ("H03", "asym40"), ("H05", "sym40"))}
ed = {k: E(f"A-VAL-baseline-{k}-erken_durdurma_kehanet_basligi") for k in ["sym0", "sym10", "sym20", "sym40", "asym20", "asym40"]}
edmax = max(ed.values(), key=lambda x: x["ort_tam"])
digerleri = sorted({hu(v["ort_tam"]) for v in ed.values() if v is not edmax})
assert len(digerleri) == 1, digerleri  # dipnot d: diğer koşullarda başlık tek değer
nsec = E("A-VAL-baseline-sym40-gurultulu_val_secim_farki")
dB, dH = "A-VAL-baseline-asym40-val_sinif_5_dog_acc", "A-VAL-H03-asym40-val_sinif_5_dog_acc"
# H05 Holm-2 (H05 iki koşulda ölçüldü → aile = {sym0, sym40}); her test ayrı düzeltilir.
H05C = {k: E(f"C-VAL-H05vH02-{k}") for k in ("sym0", "sym40")}
H05_es = holm({k: c["p_es"] for k, c in H05C.items()})
H05_W = holm({k: c["p_W"] for k, c in H05C.items()})
H05H = {k: (H05_es[k], H05_W[k]) for k in H05C}
# İki tepeli dağılım işareti: tohum değerleri hem <%25 hem >%75 kümelerinde yer alıyorsa
iki_tepeli = any(x < 25 for x in E(dH)["seed_degerleri_tam"]) and any(x > 75 for x in E(dH)["seed_degerleri_tam"])


def iki_satir(ust, alt):
    """Hücre içi iki satır (paket gerektirmez)."""
    return f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{ust}\\\\{alt}\\end{{tabular}}"


KOPEK_HUCRE = iki_satir(f"{hu(ort(dB), 1)} $\\to$ {hu(ort(dH), 1)}", "(iki tepeli)$^{b}$" if iki_tepeli else "$^{b}$")
iz("t5", "H01 ΔGO", ["C-VAL-H01vbaseline-GO", "MAL-HAM-H01-sym40-kat"])
iz("t5", "H01 Δboşluk", ["C-VAL-H01vbaseline-dBosluk"])
iz("t5", "H03", ["C-VAL-H03vbaseline-asym40", "MAL-HAM-H03-asym40-kat"])
iz("t5", "H03 köpek", [dB, dH])
iz("t5", "H05", ["C-VAL-H05vH02-sym40", "C-VAL-H05vH02-sym0", "MAL-HAM-H05-sym40-kat"])
iz("t5", "erken durdurma", [v["id"] for v in ed.values()] + [nsec["id"]])
sat = [
    f"H01 & LS 0.2 $\\to$ 0 & $\\Delta$GO & {dcell('C-VAL-H01vbaseline-GO')} & {hu(mal['H01'])} & bırakıldı \\\\",
    # boşluk = sym0 − GO (Tablo E01 kuralı): daralma (negatif) iyi → yon="dusuk"
    f" & & $\\Delta$boşluk$^{{a}}$ & {dcell('C-VAL-H01vbaseline-dBosluk', yon='dusuk')} & & \\\\",
    f"H03 & + ileri kayıp düzeltmesi, $\\hat{{T}}$ gürültülü veriden & $\\Delta$asym40 & "
    f"{dcell('C-VAL-H03vbaseline-asym40')} & {hu(mal['H03'])} & bırakıldı \\\\",
    f" & & köpek doğruluğu [\\%], asym40 & {KOPEK_HUCRE} & & \\\\",
    f"H05 & H02'de sert $\\to$ yumuşak hedef & $\\Delta$sym40 (H02'ye göre) & "
    f"{dcell('C-VAL-H05vH02-sym40', p_holm=H05H['sym40'])} & {hu(mal['H05'])} & kapatıldı$^{{c}}$ \\\\",
    f" & & $\\Delta$sym0 (H02'ye göre) & {dcell('C-VAL-H05vH02-sym0', p_holm=H05H['sym0'])} & & \\\\",
    f"Erken durdurma & kehanet: temiz-val tepe epoch'u & en büyük başlık [puan], {edmax['kosul']} & "
    f"{sg(edmax['ort_tam'])}\\,$\\pm$\\,{hu(edmax['std_tam'])} & -- & elendi$^{{d}}$ \\\\",
    f" & gürültülü-val ile seçim & seçim $-$ son [puan], sym40 & {sg(nsec['ort_tam'])}\\,$\\pm$\\,{hu(nsec['std_tam'])} & & \\\\",
]
t = ACIK + (
    "\\caption{Başarısız denemeler ve elenen strateji (val5k, $n=5$). Renk: referansa göre anlamlı \\iyi{iyi}/\\kotu{kötü}; "
    "maliyet temel reçete eğitiminin katı.}\\label{tab:basarisiz}\n"
    "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{1.45cm} >{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X c c l@{}}\n\\toprule\n"
    "Deneme & Tek fark & Ölçüt (val) & Değer ($p$) & Maliyet [$\\times$] & Karar \\\\\n\\midrule\n"
    + "\n".join(sat) + "\n\\botrule\n\\end{tabularx}\n"
    "\\footnotetext{$p$: eşleştirilmiş ve Welch $t$'nin büyüğü; anlamlı = ikisi de $p<0.05$. H05 satırları Holm-2 "
    "(hipotezin iki koşulu) düzeltmeli; H01 $\\Delta$GO (birincil uç nokta), $\\Delta$boşluk ve tek koşullu H03 düzeltmesiz. "
    "$^{a}$(sym0$-$GO) boşluğunun temel reçeteye göre değişimi (Tablo~\\ref{tab:epoch} ile aynı kural; ön-kayıt aynı ölçütü "
    "ters işaretle tanımlar); ön-kayıtlı öldürme ölçütü. $^{b}$Tohum değerleri "
    + ", ".join(hu(x, 1) for x in E(dH)["seed_degerleri_tam"]) +
    "; kedi$\\leftrightarrow$köpek takası. $^{c}$Yararsızlık (futility) gerekçesiyle kapatıldı, GO ölçülmedi. "
    f"$^{{d}}$Ön-kayıt yazılmadı; diğer koşullarda başlık {digerleri[0]}.}}\n"
) + KAPA
yaz("t5_basarisiz", t)

# =========================================================== T6 E01 epoch taraması (val-only mekanizma ölçümü)
# Sütun tanımı (S8): (başlık, kanıt-id kalıbı, kıyas-id kalıbı, yon, biçim). 8 epoch = referans satırı (nötr).
T6_SUT = [
    ("sym0 [\\%]", "A-E01-ep{e}-sym0-val_acc", "C-E01-val_acc-ep{e}vep8-sym0", "yuksek", "pm"),
    ("sym40~$\\pm$\\,SE", "A-E01-ep{e}-sym40-gurultu_boslugu", "C-E01-dGap-ep{e}vep8-sym40", "dusuk", "se"),
    ("asym40~$\\pm$\\,SE", "A-E01-ep{e}-asym40-gurultu_boslugu", "C-E01-dGap-ep{e}vep8-asym40", "dusuk", "se"),
    ("sym40", "A-E01-ep{e}-sym40-train_fit_noisy", "C-E01-train_fit_noisy-ep{e}vep8-sym40", "dusuk", "pm"),
    ("asym40", "A-E01-ep{e}-asym40-train_fit_noisy", "C-E01-train_fit_noisy-ep{e}vep8-asym40", "dusuk", "pm"),
    ("[s]", "A-E01-ep{e}-sym40-egitim_sure_sn", "C-E01-egitim_sure_sn-ep{e}vep8-sym40", "dusuk", "pm1"),
]


def t6_anl(c):
    # E01: ΔGap için bootstrap GA 0'ı dışlar; diğerleri Welch p<.05 (kayıttaki 'anlamli' alanı)
    return bool(c["anlamli"])


sat = []
for e in (8, 16, 32):
    aid_ = f"R-E01-ep{e}-sym40-s0-adim_sayisi" if e != 8 else "R-VAL-baseline-sym40-s0-adim_sayisi"
    ids, hc = [aid_], [f"{e}", f"{E(aid_)['deger']}"]
    for _, aid, cid, yon, bc in T6_SUT:
        a = E(aid.format(e=e)); ids.append(a["id"])
        if bc == "se":
            metin = f"{hu(a['deger_tam'])}\\,$\\pm$\\,{hu(a['se_welch_tam'])}"
        elif bc == "pm1":
            metin = hu(a["ort_tam"], 1)
        else:
            metin = pm(a["id"])
        if e != 8:
            c = E(cid.format(e=e)); ids.append(c["id"])
            metin = renk(metin, c["deger_tam"], t6_anl(c), yon)
        hc.append(metin)
    iz("t6", f"{e} epoch", ids)
    sat.append(" & ".join(hc) + " \\\\")
t = ACIK + (
    "\\caption{Temel reçetenin epoch taraması (val5k/train45k, $n=5$; test kullanılmadı). 8 epoch referanstır; "
    "\\iyi{mavi kalın}/\\kotu{kırmızı eğik} = ona göre anlamlı iyi/kötü.}\\label{tab:epoch}\n"
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}cccccccc@{}}\n\\toprule\n"
    " & & Temiz-val & \\multicolumn{2}{c}{Gürültü boşluğu [puan]$^{a}$} & \\multicolumn{2}{c}{Ezber $\\mu$ [\\%]$^{b}$} & Eğitim \\\\\n"
    "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
    "Epoch & Adım & " + " & ".join(s[0] for s in T6_SUT) + " \\\\\n\\midrule\n"
    + "\n".join(sat) + "\n\\botrule\n\\end{tabular*}\n"
    "\\footnotetext{Test seti açıldıktan sonra yapılmış, yalnız doğrulama/eğitim kümesinde mekanizma ölçümü; yöntem "
    "seçimine girdi değildir. Boşluk dışındaki sütunlar ort.~$\\pm$~std. Tohumlar eşleştirilmez, düzeltme yapılmaz. "
    "$^{a}$sym0 $-$ koşul temiz-val doğruluğu; $\\pm$ iki bağımsız hücre farkının Welch standart hatası (SE); anlamlılık: "
    "8 epoch'a göre değişimin bootstrap \\%95 GA'sı 0'ı dışlar. $^{b}$Gürültülü etiketli eğitim örneklerinden TTA'sız tahmini "
    "gürültülü etikete uyanların oranı. Diğer sütunlarda anlamlılık: Welch $t$, $p<0.05$. Eğitim süresi sym40 koşumları, "
    "RTX 3050 Laptop.}\n"
) + KAPA
yaz("t6_epoch_tarama", t)

# =========================================================== T7 öğretmen kalitesi + örtüşme + gürültülü-val seçimi
# Kaynak: evidence/scripts/tur1_delta.py (OGR-*, ORT-*, GVAL-*). Referans sütunlar (örneklem-içi) nötr; OOS sütunları
# kıyas kaydının anlamlılığı (Holm-5) + yönüyle.
T7_SUT = [
    ("$\\rho_\\mathrm{in}$", "A-OGR-{k}-rho_in", None, "dusuk", "y"),
    ("$\\rho_\\mathrm{OOS}$", "A-OGR-{k}-rho_oos", "C-OGR-rho-oosvin-{k}", "dusuk", "y"),
    ("in", "A-OGR-{k}-bozulan_dogru_in", None, "dusuk", "n"),
    ("OOS", "A-OGR-{k}-bozulan_dogru_oos", "C-OGR-bozulan_dogru-oosvin-{k}", "dusuk", "n"),
    ("$\\cap$/H04", "A-ORT-{k}-kesisim_bayrak_payi", None, None, "y1"),
    ("Jaccard", "A-ORT-{k}-jaccard", None, None, "y1"),
]
KISA_AD = {"baseline": "T", "H02": "H02", "H04": "H04"}


def sira(metin):
    """K-GVAL kaydındaki tam sıra 'H02>H04>baseline' → 'H02${>}$H04${>}$T'."""
    return "${>}$".join(KISA_AD[x] for x in metin.split(">"))


T7_HOLM = {}
for _, _, cid, _, _ in T7_SUT:
    if cid:
        cs = {k: E(cid.format(k=k)) for k in KOS}
        he, hw = holm({k: c["p_es"] for k, c in cs.items()}), holm({k: c["p_W"] for k, c in cs.items()})
        for k in KOS:
            T7_HOLM[cid.format(k=k)] = he[k] < .05 and hw[k] < .05
sat = []
for k in KOS + ["GO"]:
    ids, hc = [], [k]
    for _, aid, cid, yon, bc in T7_SUT:
        if k == "GO":
            hc.append("--"); continue
        a = E(aid.format(k=k)); ids.append(a["id"])
        metin = binlik(a["ort_tam"]) if bc == "n" else hu(a["ort_tam"], 2 if bc == "y" else 1)
        if cid:
            c = E(cid.format(k=k)); ids.append(c["id"])
            assert T7_HOLM[c["id"]] == bool(c["anlamli"]), c["id"]  # Holm-5 düzeltmesi kararı değiştirmez
            metin = renk(metin, c["deger"], T7_HOLM[c["id"]], yon)
        hc.append(metin)
    sr = E(f"K-GVAL-siralama-{k}"); su = E(f"A-GVAL-seed_tam_sira_uyumu-{k}"); ids += [sr["id"], su["id"]]
    assert sr["temiz_sira"].split(">")[0] == sr["secilen_temiz"] and sr["gurultulu_sira"].split(">")[0] == sr["secilen_gurultulu"]
    hc += [sira(sr["temiz_sira"]), sira(sr["gurultulu_sira"]), f"{su['uyusan_seed']}/5"]
    if k == "GO":
        sat.append("\\cmidrule(l){1-10}")
    iz("t7", k, ids)
    sat.append(" & ".join(hc) + " \\\\")
OB = E("OGR-kat-ogretmen-butcesi")
iz("t7", "dipnot", ["OGR-kat-ogretmen-butcesi", "R-VAL-baseline-sym40-s0-adim_sayisi"])
t = ACIK + (
    "\\caption{Öğretmen kalitesi (örneklem-içi ve OOS argmax), H02--H04 işaret örtüşmesi ve gürültülü-val ile seçim "
    "(keşifsel, ön-kayıtsız; train45k/val5k, $n=5$). Renk: örneklem-içine göre anlamlı \\iyi{iyi}/\\kotu{kötü}.}\\label{tab:ogretmen}\n"
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccccc@{}}\n\\toprule\n"
    " & \\multicolumn{2}{c}{Kalan [\\%]$^{a}$} & \\multicolumn{2}{c}{Bozulan$^{b}$} & "
    "\\multicolumn{2}{c}{Örtüşme [\\%]$^{c}$} & \\multicolumn{3}{c}{Val5k ile sıralama$^{d}$} \\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-10}\n"
    "Koşul & " + " & ".join(s[0] for s in T7_SUT) + " & temiz & gürültülü & tohum \\\\\n\\midrule\n"
    + "\n".join(sat) + "\n\\botrule\n\\end{tabular*}\n"
    "\\footnotetext{Yalnız ölçüm: OOS argmax ile yeniden etiketlenmiş kümeyle eğitim koşulmadı; OOS tahminleri H04'ün "
    f"$K=4$ kat öğretmenlerinden ({binlik(OB['n_egitim'])} örnek, {OB['deger']} adım), örneklem-içi tahminler H02'nin "
    f"öğretmeninden (45\\,000 örnek, {ADIM_TEMEL} adım). Anlamlı = eşleştirilmiş ve Welch $t$ ikisi de $p<0.05$ (Holm-5, beş koşul). "
    "$^{a}$Kalan gürültü $\\rho$: argmax etiketin gerçek etiketten farklı olduğu eğitim örneği oranı ($\\rho_\\mathrm{in}$ = H02'nin eğitim kümesi). "
    "$^{b}$Doğru etiketi yanlışa çevrilen örnek sayısı (in: örneklem-içi). "
    "$^{c}$$\\cap$/H04: H04 bayraklarından H02'nin de değiştirdiği pay; Jaccard: iki kümenin kesişim/birleşim oranı. "
    "$^{d}$Ortalama temiz/gürültülü val5k doğruluğuna göre büyükten küçüğe sıra (T: temel reçete); tohum: üç yöntemin "
    "tam sırasının iki val kümesinde aynı olduğu tohum sayısı.}\n"
) + KAPA
yaz("t7_ogretmen", t)


# =========================================================== Ek A: deney turları (tab:ek-tur)
def tn(tur, kat):
    return E(f"TUR-{tur}-{kat}-n")["deger"]


def toplam(tur):
    return sum(k["deger"] for i, k in K.items() if i.startswith(f"TUR-{tur}-") and i.endswith("-n"))


assert sum(toplam(t_) for t_ in ("0", "1", "2", "Test", "E01")) == E("TUR-toplam-n")["deger"]
iz("ta", "koşum sayıları", sorted(i for i in K if i.startswith("TUR-")))
ek_tur = [
    ("0", "Replikasyon (resmî protokol) ve temel reçetenin gürültü matrisi (6 koşul $\\times$ 5 tohum)",
     f"{toplam('0')} ({tn('0', 'tam')} tam; {tn('0', 'duman')} duman/ön-uçuş)", "Replikasyon tolerans içinde"),
    ("1", "H01, H02, H03 (yararsızlık denetimi: yalnız asym40)",
     f"{toplam('1')} (H01 {tn('1', 'H01')}, H02 {tn('1', 'H02')}, H03 {tn('1', 'H03')}; {tn('1', 'duman')} duman/ön-uçuş)",
     "H01 bırakıldı; H02 incelemeye alındı, sonraki tur için koşullu taban; H03 bırakıldı"),
    ("2", "H04, H05 (yararsızlık denetimi: sym0 ve sym40), D01 (sym0, tohum 5--9)",
     f"{toplam('2')} (H04 {tn('2', 'H04')}, H05 {tn('2', 'H05')}, D01 {tn('2', 'D01')}; {tn('2', 'duman')} duman/ön-uçuş)",
     "H04 sürdürüldü; H05 incelemeye alındı, yararsızlık gerekçesiyle kapatıldı; D01 bedel saptanamadı"),
    ("Test", "Temel reçete, H02, H04; 5 koşul $\\times$ 5 tohum, bir kez",
     f"{toplam('Test')} ({tn('Test', 'grup')} grup, {tn('Test', 'tam')} tohum sonucu)",
     "Eş-kazanan H02 ve H04 (karar testten önce)"),
    ("E01", "Epoch taraması: 16 ve 32 epoch $\\times$ sym0, sym40, asym40 $\\times$ 5 tohum (test sonrası, yalnız val5k)",
     f"{toplam('E01')} ({tn('E01', 'tam')} tam; {tn('E01', 'duman')} duman)",
     "Hipotez desteklendi; büyüklük ön-kayıtlı bandı aştı"),
]
t = (
    "\\begin{table}[!htbp]\n\\centering\\small\n"
    "\\caption{Deney turları: hipotez ve ölçümler, kayıtlı koşum sayısı ve ön-kayıtlı kurala göre karar.}\\label{tab:ek-tur}\n"
    "\\begin{tabularx}{\\textwidth}{@{}l>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}p{0.24\\textwidth}"
    ">{\\raggedright\\arraybackslash}X@{}}\n\\toprule\n"
    "Tur & Hipotez/ölçüm & Koşum & Karar \\\\\n\\midrule\n"
    + "\n".join(" & ".join(r) + " \\\\" for r in ek_tur) + "\n\\botrule\n\\end{tabularx}\n"
) + KAPA
yaz("ta_ek_tur", t)

# =========================================================== Ek D: CIFAR-10N pilotu (tab:ek-cifarn)
W, A_ = "c10n-worst", "c10n-aggre"


def gaN(i):
    return E(i)["ga95_tam"]


def n01_d(cid):
    c = E(cid)
    a = c["p_es"] < .05 and c["p_W"] < .05
    return f"{renk(sg(dt(cid)), dt(cid), a, 'yuksek')} {ga(c['ga95_tam'])}"


cif = []
for kos, ad in ((W, "\\emph{worst}"), (A_, "\\emph{aggre}")):
    mu8 = f"A-N01-baseline-{kos}-train_fit_noisy"
    hc = [ad, hu(ort(f"A-VAL-baseline-{kos}-egitim_gercek_gurultu_orani")), f"{hu(ort(mu8))} {ga(gaN(mu8))}",
          hu(ort(f"A-N01-baseline-{kos}-val_acc")), n01_d(f"C-N01-h02-relabelvbaseline-{kos}")]
    ids = [f"A-VAL-baseline-{kos}-egitim_gercek_gurultu_orani", mu8, f"A-N01-baseline-{kos}-val_acc",
           f"C-N01-h02-relabelvbaseline-{kos}"]
    if kos == W:
        mu32 = f"A-N01-e01-ep32-{kos}-train_fit_noisy"
        hc += [f"{n01_d(f'C-N01-h04-cleanlabvbaseline-{kos}')} ({hu(dt(f'MAL-N01-h04-cleanlab-{kos}-kat'))})",
               f"{hu(ort(mu32))} {ga(gaN(mu32))}"]
        ids += [f"C-N01-h04-cleanlabvbaseline-{kos}", f"MAL-N01-h04-cleanlab-{kos}-kat", mu32]
    else:
        hc += ["---", "---"]
    iz("td", kos, ids)
    cif.append(" & ".join(hc) + " \\\\")
t = (
    "\\begin{table}[!htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2pt}\n"
    "\\caption{CIFAR-10N pilotu: ezber $\\mu$ [\\%], temel reçetenin val5k doğruluğu [\\%] ve temel reçeteye göre fark "
    "$\\Delta$ [puan] (ort.\\ ve \\%95 GA, $n=5$). \\iyi{Mavi kalın} = anlamlı iyi (iki test de $p<0.05$); düz = anlamsız.}"
    "\\label{tab:ek-cifarn}\n"
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccc@{}}\n\\toprule\n"
    "Etiket & hatalı & $\\mu_8$ & temel & H02 $\\Delta$ & H04 $\\Delta$ ($\\kappa$) & $\\mu_{32}$ \\\\\n\\midrule\n"
    + "\n".join(cif) + "\n\\botrule\n\\end{tabular*}\n"
    "\\footnotetext{Hatalı: train45k'de insan etiketinin temiz etiketten farklı olduğu örneklerin yüzdesi. $\\kappa$: temel "
    "reçeteye göre algoritmik eğitim süresi. $\\mu_{32}$: 32 epoch, yalnız val koşumu. ---: koşulmadı.}\n"
) + KAPA
yaz("td_ek_cifarn", t)

json.dump(IZ, open(f"{TD}/kanit_izleri.json", "w"), ensure_ascii=False, indent=1)
print("yazıldı:", f"{TD}/kanit_izleri.json")
