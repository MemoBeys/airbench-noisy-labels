#!/usr/bin/env python3
"""Üretilen tablo dosyalarını paper/main.tex'teki tablo ortamlarıyla karşılaştırır.

Her tablo \\label{...} ile bulunur; main.tex'te ve üretilmiş dosyada bu etiketi içeren \\begin{table}...\\end{table}
ortamı çıkarılır. Normalleştirme YALNIZ boşluktur (her boşluk dizisi tek boşluğa indirilir, uçlar kırpılır);
yorumlar, makrolar ve sayılar olduğu gibi karşılaştırılır. Fark varsa belirteç (boşlukla ayrılmış) düzeyinde diff basılır.

Çıkış kodu: 0 yalnız bütün tablolar birebir aynıysa.
Kullanım: python3 evidence/scripts/tablo_karsilastir.py
"""
import difflib
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
TEX = (R.parent / "expected" / "paper_tables.tex").read_text(encoding="utf-8")  # makaledeki tablo ortamları
TD = R / "evidence" / "tables"

# (etiket, üretilmiş dosya, üretici)
TABLOLAR = [
    ("tab:replikasyon", TD / "t1_replikasyon.tex", "evidence/scripts/build_tables.py"),
    ("tab:epoch", TD / "t6_epoch_tarama.tex", "evidence/scripts/build_tables.py"),
    ("tab:ana", TD / "t2_ana_sonuc.tex", "evidence/scripts/build_tables.py"),
    ("tab:muhasebe", TD / "t4_muhasebe.tex", "evidence/scripts/build_tables.py"),
    ("tab:ablasyon", TD / "t3_ablasyon.tex", "evidence/scripts/build_tables.py"),
    ("tab:ogretmen", TD / "t7_ogretmen.tex", "evidence/scripts/build_tables.py"),
    ("tab:basarisiz", TD / "t5_basarisiz.tex", "evidence/scripts/build_tables.py"),
    ("tab:ek-tur", TD / "ta_ek_tur.tex", "evidence/scripts/build_tables.py"),
    ("tab:ek-go", R / "analiz" / "ek_tamamlayici.tex", "analiz/ek_tamamlayici.py"),
    ("tab:ek-kosul", R / "analiz" / "ek_tamamlayici.tex", "analiz/ek_tamamlayici.py"),
    ("tab:ek-cifarn", TD / "td_ek_cifarn.tex", "evidence/scripts/build_tables.py"),
]


def ortam(metin, etiket):
    """etiket'i içeren \\begin{table}...\\end{table} ortamını döndürür (yoksa None)."""
    i = metin.find(f"\\label{{{etiket}}}")
    if i < 0:
        return None
    b = metin.rfind("\\begin{table}", 0, i)
    e = metin.find("\\end{table}", i)
    if b < 0 or e < 0:
        return None
    return metin[b:e + len("\\end{table}")]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    etiketler = set(re.findall(r"\\label\{(tab:[^}]+)\}", TEX))
    kapsanan = {t[0] for t in TABLOLAR}
    eksik_kapsam = sorted(etiketler - kapsanan)
    hata = 0
    print(f"{'etiket':<18} {'üretici':<38} birebir")
    for etiket, dosya, uretici in TABLOLAR:
        a = ortam(TEX, etiket)
        if a is None:
            print(f"{etiket:<18} {uretici:<38} HAYIR (main.tex'te yok)"); hata += 1; continue
        if not dosya.exists():
            print(f"{etiket:<18} {uretici:<38} HAYIR (dosya yok: {dosya.relative_to(R)})"); hata += 1; continue
        b = ortam(dosya.read_text(encoding="utf-8"), etiket)
        if b is None:
            print(f"{etiket:<18} {uretici:<38} HAYIR (dosyada etiket yok)"); hata += 1; continue
        if norm(a) == norm(b):
            print(f"{etiket:<18} {uretici:<38} EVET")
            continue
        hata += 1
        print(f"{etiket:<18} {uretici:<38} HAYIR")
        ta, tb = norm(a).split(" "), norm(b).split(" ")
        sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            bag = " ".join(ta[max(0, i1 - 3):i1])
            print(f"    [{op}] …{bag}  main.tex: «{' '.join(ta[i1:i2])}»  üretilen: «{' '.join(tb[j1:j2])}»")
    if eksik_kapsam:
        print("Karşılaştırılmayan main.tex tablo etiketleri:", ", ".join(eksik_kapsam)); hata += len(eksik_kapsam)
    print(f"\nKarşılaştırılan: {len(TABLOLAR)}, farklı/eksik: {hata}")
    return 0 if hata == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
