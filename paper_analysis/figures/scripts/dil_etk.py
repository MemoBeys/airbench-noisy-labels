#!/usr/bin/env python3
"""Şekil dil seçeneği (Faz 7, 2026-11-26): f1–f5 şekil dosyalarındaki İngilizce yazıları \\etk{TR}{EN} makrosuna sarar.
\\etk varsayılan olarak Türkçeyi seçer (\\providecommand{\\etk}[2]{#1}); main_en.tex \\newcommand{\\etk}[2]{#2} tanımlar.
Sayılar ve veri dosyaları iki dilde aynıdır (tek kaynak). Tek seferlik dönüşüm; her eşleşme beklenen sayıda geçmelidir."""
from pathlib import Path
F = Path(__file__).resolve().parents[1]
def e(tr, en): return "\\etk{" + tr + "}{" + en + "}"
SINIF = {"airplane": "uçak", "automobile": "otomobil", "bird": "kuş", "cat": "kedi", "deer": "geyik", "dog": "köpek",
         "frog": "kurbağa", "horse": "at", "ship": "gemi", "truck": "kamyon"}
YB = [("Baseline", "Temel reçete"), ("H02 relabel", "H02 yeniden etiketleme"), ("H04 cleanlab", "H04 CL temizleme")]
D = {
 "f1_isi_haritasi.tex": [
  ("title={(a) Test10k: accuracy [\\%] and $\\Delta$ vs.\\ baseline [pp]}",
   "title={" + e("(a) Test10k: doğruluk [\\%] ve temel reçeteye göre $\\Delta$ [puan]", "(a) Test10k: accuracy [\\%] and $\\Delta$ vs.\\ baseline [pp]") + "}", 1),
  ("yticklabels={H04 cleanlab, H02 relabel, Baseline}",
   "yticklabels={" + ", ".join(e(tr, en) for en, tr in reversed(YB)) + "}", 1),
  ("title={(b) Val5k: $\\Delta$ vs.\\ baseline [pp], all hypothesis cards}",
   "title={" + e("(b) Val5k: temel reçeteye göre $\\Delta$ [puan], tüm hipotezler", "(b) Val5k: $\\Delta$ vs.\\ baseline [pp], all hypotheses") + "}", 1),
  ("yticklabels={H05 soft relabel, H04 cleanlab, H03 forward $\\hat{T}$, H02 relabel, H01 LS\\,=\\,0}",
   "yticklabels={" + ", ".join([e("H05 yumuşak hedef", "H05 soft relabel"), e("H04 CL temizleme", "H04 cleanlab"),
                                e("H03 ileri $\\hat{T}$", "H03 forward $\\hat{T}$"), e("H02 yeniden etiketleme", "H02 relabel"),
                                "H01 LS\\,=\\,0"]) + "}", 1)],
 "f2_go_nokta.tex": [
  ("xticklabels={Baseline, H02 relabel, H04 cleanlab}", "xticklabels={" + ", ".join(e(tr, en) for en, tr in YB) + "}", 1),
  ("ylabel={GO accuracy [\\%]}", "ylabel={" + e("GO doğruluğu [\\%]", "GO accuracy [\\%]") + "}", 1),
  ("{Val5k (open)}", "{" + e("Val5k (boş)", "Val5k (open)") + "}", 1),
  ("{Test10k (filled)}", "{" + e("Test10k (dolu)", "Test10k (filled)") + "}", 1)],
 "f3_asym40_sinif.tex": [
  ("{(a) Per-class test accuracy, asym40}", "{" + e("(a) Sınıf başına test doğruluğu, asym40", "(a) Per-class test accuracy, asym40") + "}", 1),
  ("{Accuracy [\\%]}", "{" + e("Doğruluk [\\%]", "Accuracy [\\%]") + "}", 1),
  ("xticklabels={bird, deer, truck, cat, dog, airplane, automobile, frog, horse, ship}",
   "xticklabels={" + ", ".join(e(SINIF[c], c) for c in "bird deer truck cat dog airplane automobile frog horse ship".split()) + "}", 1),
  ("{cat$\\leftrightarrow$dog swap}", "{" + e("kedi$\\leftrightarrow$köpek takası", "cat$\\leftrightarrow$dog swap") + "}", 2),
  ("\\addlegendentry{Baseline}", "\\addlegendentry{" + e("Temel reçete", "Baseline") + "}", 1),
  ("\\addlegendentry{H02 relabel}", "\\addlegendentry{" + e("H02 yeniden etiketleme", "H02 relabel") + "}", 1),
  ("\\addlegendentry{H04 cleanlab}", "\\addlegendentry{" + e("H04 CL temizleme", "H04 cleanlab") + "}", 1),
  ("{flipped source classes}", "{" + e("çevrilen kaynak sınıflar", "flipped source classes") + "}", 1),
  ("{untouched classes}", "{" + e("dokunulmayan sınıflar", "untouched classes") + "}", 1),
  ("{(b) Leakage into the flip target, asym40}", "{" + e("(b) Çevirme hedefine kaçak, asym40", "(b) Leakage into the flip target, asym40") + "}", 1),
  ("{Source$\\to$target rate [\\%]}", "{" + e("Kaynak$\\to$hedef oranı [\\%]", "Source$\\to$target rate [\\%]") + "}", 1)]
  + [("{" + a + "\\,$\\rightarrow$\\," + b + "}", "{" + e(SINIF[a] + "\\,$\\rightarrow$\\," + SINIF[b], a + "\\,$\\rightarrow$\\," + b) + "}", 1)
     for a, b in (("truck", "automobile"), ("bird", "airplane"), ("deer", "horse"), ("cat", "dog"), ("dog", "cat"))],
 "f4_maliyet.tex": [
  ("{Algorithmic training cost [$\\times$ baseline]}", "{" + e("Algoritmik eğitim maliyeti [$\\times$ temel reçete]", "Algorithmic training cost [$\\times$ baseline]") + "}", 1),
  ("{GO accuracy [\\%]}", "{" + e("GO doğruluğu [\\%]", "GO accuracy [\\%]") + "}", 1),
  ("{Val5k (open)}", "{" + e("Val5k (boş)", "Val5k (open)") + "}", 1),
  ("{Test10k (filled)}", "{" + e("Test10k (dolu)", "Test10k (filled)") + "}", 1),
  ("{Baseline}", "{" + e("Temel reçete", "Baseline") + "}", 1),
  ("{H02 relabel ($2\\times$)}", "{" + e("H02 yeniden etiketleme ($2\\times$)", "H02 relabel ($2\\times$)") + "}", 1),
  ("{H04 cleanlab}", "{" + e("H04 CL temizleme", "H04 cleanlab") + "}", 1)],
 "f4b_egri.tex": [
  ("{Clean val accuracy, no TTA [\\%]}", "{" + e("Temiz val doğruluğu, TTA'sız [\\%]", "Clean val accuracy, no TTA [\\%]") + "}", 1),
  ("{Baseline (noisy labels)}", "{" + e("Temel reçete (gürültülü etiketler)", "Baseline (noisy labels)") + "}", 1),
  ("{H02 student (relabelled)}", "{" + e("H02 öğrencisi (yeniden etiketli)", "H02 student (relabelled)") + "}", 1)],
 "f5_epoch_tarama.tex": [
  ("{Training epochs (log$_2$ scale)}", "{" + e("Eğitim epoch sayısı (log$_2$ ölçek)", "Training epochs (log$_2$ scale)") + "}", 1),
  ("{(a) Clean validation accuracy}", "{" + e("(a) Temiz doğrulama doğruluğu", "(a) Clean validation accuracy") + "}", 1),
  ("{Clean val accuracy, TTA2 [\\%]}", "{" + e("Temiz val doğruluğu, TTA2 [\\%]", "Clean val accuracy, TTA2 [\\%]") + "}", 1),
  ("{sym0 (clean)}", "{" + e("sym0 (temiz)", "sym0 (clean)") + "}", 1),
  ("{(b) Memorization of noisy labels}", "{" + e("(b) Gürültülü etiketlerin ezberlenmesi", "(b) Memorization of noisy labels") + "}", 1),
  ("{Memorized noisy labels [\\%]}", "{" + e("Ezberlenen gürültülü etiketler [\\%]", "Memorized noisy labels [\\%]") + "}", 1)],
}
for ad, L in D.items():
    p = F / ad; t = p.read_text(encoding="utf-8")
    assert "\\etk{" not in t, f"{ad}: zaten dönüştürülmüş"
    for eski, yeni, n in L:
        assert t.count(eski) == n, (ad, eski, t.count(eski)); t = t.replace(eski, yeni)
    a = "\\providecommand{\\figyol}{../figures}\n"; assert t.count(a) == 1, ad
    t = t.replace(a, a + "\\providecommand{\\etk}[2]{#1}% dil: TR varsayılan; main_en.tex \\etk'i #2 yapar\n")
    p.write_text(t, encoding="utf-8"); print(ad, len(L), "değişiklik")
