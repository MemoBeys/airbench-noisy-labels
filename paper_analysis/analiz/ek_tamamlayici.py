#!/usr/bin/env python3
"""Ek B (ön-kayıtsız tamamlayıcı çözümleme) LaTeX'ini analiz/stats_audit_out.json'dan üretir.
Elle sayı girilmez; yuvarlama makalenin kuralıyla (half-up). Çıktı: analiz/ek_tamamlayici.tex (main.tex'e aynen yapıştırılır).
Kullanım: python3 analiz/ek_tamamlayici.py
"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

R = Path(__file__).resolve().parents[1]
O = json.loads((R / "analiz" / "stats_audit_out.json").read_text(encoding="utf-8"))
K5 = ["sym0", "sym20", "sym40", "asym20", "asym40"]


def hu(x, d=2):
    return str(Decimal(f"{float(x):.9f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def sg(x, d=2):
    s = hu(x, d)
    return s.replace("-", "$-$") if s.startswith("-") else "$+$" + s


def ng(x, d=2):
    s = hu(x, d)
    return s.replace("-", "$-$")


def ga(a, d=2):
    return f"[{ng(a[0], d)}, {ng(a[1], d)}]"


def pf(p):
    return "$<$0.001" if p < 0.001 else hu(p, 3)


TB = O["test_bootstrap"]; MC = O["mcnemar_test"]
ANA = {"H02vsT": O["ana"]["test|H02"], "H04vsT": O["ana"]["test|H04"], "H04vsH02": O["h04_vs_h02_test"]}
AD = {"H02vsT": "H02 $-$ temel", "H04vsT": "H04 $-$ temel", "H04vsH02": "H04 $-$ H02"}

L = [r"\section{Tamamlayıcı istatistiksel çözümlemeler (ön-kayıtsız)}\label{sec:ek-tamamlayici}", "",
     r"Bu ekteki çözümlemeler test açıldıktan sonra, kayıtlı test tahminleri üzerinde hesaplanmış ön-kayıtsız (keşifsel) "
     r"tamamlayıcı çözümlemelerdir; yeni eğitim içermezler ve hiçbir karara girdi değildir. Ana metindeki $t$ testleri yalnız "
     r"tohum varyansını içerir ve $n=5$'te normallik varsayımına dayanır. Burada iki ek varyans kaynağı ve dağılımdan bağımsız "
     r"testler raporlanır. \emph{Görüntü bootstrap'ı}: modeller sabit tutulur, test10k'nın 10\,000 görüntüsü yerine konarak "
     r"yeniden örneklenir (10\,000 tekrar). \emph{İki yönlü bootstrap}: her tekrarda beş tohum ve test görüntüleri birbirinden "
     r"bağımsız yeniden örneklenir; tohum ile görüntü varyansını birlikte taşır. \emph{McNemar}: her (koşul, tohum) çiftinde "
     r"temel reçete ile yöntemin örnek düzeyinde uyuşmayan tahminleri üzerinde kesin binom testi. \emph{İşaret-çevirme}: "
     r"eşleştirilmiş tohum farklarında kesin permütasyon testi; $n=5$'te ulaşılabilecek en küçük iki yönlü $p$ 0.0625'tir.", ""]

# Tablo B1: GO
L += [r"\begin{table}[!htbp]", r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
      r"\caption{Test10k'da gürültülü-koşul ortalaması (GO) farkı [puan] için üç güven aralığı (GA) ve tohum düzeyinde dağılım denetimleri (ön-kayıtsız).}\label{tab:ek-go}",
      r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}", r"\toprule",
      r" & & \multicolumn{3}{c}{\%95 GA} & & & & \\", r"\cmidrule(lr){3-5}",
      r"Kıyas & $\Delta$ & tohum ($t$) & görüntü & tohum$\times$görüntü & yön & $d_z$ & $p_\mathrm{SW}$ & $p_\mathrm{iç}$ \\",
      r"\midrule"]
for k in ("H02vsT", "H04vsT", "H04vsH02"):
    a = ANA[k]["GO"]; npos = a["n_pozitif"] if a["d"] > 0 else 5 - a["n_pozitif"]
    L.append(f"{AD[k]} & {sg(a['d'])} & {ga(a['ga_t'])} & {ga(TB[k]['GO_goruntu_GA'])} & {ga(TB[k]['GO_iki_yonlu_GA'])} & "
             f"{npos}/5 & {sg(a['dz'])} & {hu(a['shapiro'], 3)} & {hu(a['p_signflip'], 4)} \\\\")
L += [r"\botrule", r"\end{tabular*}",
      r"\footnotetext{Yön: farkın işaretinin ortalamayla aynı olduğu tohum sayısı. $d_z$: ortalama farkın fark standart sapmasına oranı. "
      r"$p_\mathrm{SW}$: eşleştirilmiş farklarda Shapiro--Wilk; $p_\mathrm{iç}$: iki yönlü kesin işaret-çevirme. Görüntü ve iki yönlü bootstrap: "
      r"10\,000 tekrar, yüzdelik aralık.}", r"\end{table}", ""]

# Tablo B2: koşul düzeyi
L += [r"\begin{table}[!htbp]", r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
      r"\caption{Test10k'da koşul düzeyinde görüntü bootstrap GA'sı [puan] ve örnek düzeyinde McNemar testleri (ön-kayıtsız).}\label{tab:ek-kosul}",
      r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccc@{}}", r"\toprule",
      r"Kıyas & Ölçü & sym0 & sym20 & sym40 & asym20 & asym40 \\", r"\midrule"]
for k in ("H02vsT", "H04vsT", "H04vsH02"):
    L.append(f"{AD[k]} & $\\Delta$ & " + " & ".join(sg(ANA[k][c]["d"]) for c in K5) + r" \\")
    L.append(" & görüntü GA & " + " & ".join(ga(TB[k]["kosul_goruntu_GA"][c]) for c in K5) + r" \\")
    cells = []
    for c in K5:
        m = MC[f"{k.replace('vs', 'vs')}|{c}"]
        cells.append(f"{m['anlamli_tohum']}/5 ({m['yon_lehte']}/5)")
    L.append(" & McNemar & " + " & ".join(cells) + r" \\")
    L.append(" & $p_\\mathrm{SW}$ & " + " & ".join(hu(ANA[k][c]["shapiro"], 3) for c in K5) + r" \\")
    if k != "H04vsH02":
        L.append(r"\addlinespace")
L += [r"\botrule", r"\end{tabular*}",
      r"\footnotetext{McNemar: $p<0.05$ olan tohum sayısı / 5 (parantez içinde: uyuşmayan örneklerde yöntemin lehine olan tohum sayısı; "
      r"H04 $-$ H02 satırında H04 lehine). $p_\mathrm{SW}$: eşleştirilmiş tohum farklarında Shapiro--Wilk.}", r"\end{table}", ""]

h02, h04, hh = ANA["H02vsT"], ANA["H04vsT"], ANA["H04vsH02"]
L += [r"Test kümesinin örneklem varyansı eklendiğinde GO farklarının hiçbirinin yönü ya da anlamlılığı değişmez: iki yönlü aralıklar "
      f"H02 için {ga(TB['H02vsT']['GO_iki_yonlu_GA'])}, H04 için {ga(TB['H04vsT']['GO_iki_yonlu_GA'])}, H04 $-$ H02 için "
      f"{ga(TB['H04vsH02']['GO_iki_yonlu_GA'])} puandır (Tablo~\\ref{{tab:ek-go}}). "
      r"Koşul düzeyinde görüntü aralıkları, H02'nin dört gürültülü koşulundaki kazancı ve sym0 bedelini, H04'ün de dört gürültülü "
      r"koşuldaki kazancını 0'dan ayırır; H04'ün sym0 farkı 0'ı içerir (Tablo~\ref{tab:ek-kosul}). Tohum başına McNemar kanıtı en zayıf "
      f"asym20'dedir: kazanç {hu(h02['asym20']['d'])}--{hu(h04['asym20']['d'])} puan, yani yaklaşık 50 test görüntüsüdür. "
      r"$n=5$'te Shapiro--Wilk'in gücü düşüktür; normallik yalnız test H02 sym20 farklarında "
      f"($p_\\mathrm{{SW}}={hu(h02['sym20']['shapiro'], 3)}$) ve val5k'da H04 sym0 farklarında "
      f"($p_\\mathrm{{SW}}={hu(O['ana']['val|H04']['sym0']['shapiro'], 3)}$) reddedilir. Beş farkın beşinin aynı yönde olduğu bütün "
      r"kıyaslarda işaret-çevirme $p$'si ulaşılabilecek en küçük değer olan 0.0625'tir; ana metindeki $p<0.001$ değerleri bu yüzden "
      r"$t$ testinin varsayımına dayanır, etki büyüklükleri ise büyüktür ($d_z$ Tablo~\ref{tab:ek-go})."]
(R / "analiz" / "ek_tamamlayici.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("yazıldı: analiz/ek_tamamlayici.tex")
