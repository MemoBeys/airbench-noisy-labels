#!/usr/bin/env python3
"""Dil denetimi: her şekil dosyasında \\etk{TR}{EN} açılımları; (1) EN açılımı dil seçeneğinden önceki dosyaya (git ref) eşit mi,
(2) TR ve EN açılımlarının sayı çoklu-kümesi (yorumlar hariç) aynı mı. Kullanım: python3 dil_denetim.py [git_ref]"""
import re, subprocess, sys
from collections import Counter
from pathlib import Path
M = Path(__file__).resolve().parents[2]; REF = sys.argv[1] if len(sys.argv) > 1 else None
SATIR = "\\providecommand{\\etk}[2]{#1}% dil: TR varsayılan; main_en.tex \\etk'i #2 yapar\n"
def ac(s, i):
    while "\\etk{" in s:
        k = s.index("\\etk{"); j = k + 4; A = []
        for _ in range(2):
            assert s[j] == "{"; st = j + 1; d = 1; j += 1
            while d: d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
            A.append(s[st:j - 1])
        s = s[:k] + A[i] + s[j:]
    return s
def sayi(s): return Counter(re.findall(r"\d+(?:[.,]\d+)?", "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in s.split("\n"))))
hata = 0
for p in sorted((M / "figures").glob("f*.tex")):
    t = p.read_text(encoding="utf-8")
    if "\\etk{" not in t: continue
    tr, en = ac(t, 0), ac(t, 1)
    ok_sayi = sayi(tr) == sayi(en)
    ok_ref = None
    if REF:
        eski = subprocess.run(["git", "show", f"{REF}:figures/{p.name}"], capture_output=True, text=True, cwd=M).stdout
        ok_ref = en.replace(SATIR, "") == eski
    hata += (not ok_sayi) + (ok_ref is False)
    print(f"{p.name}: TR/EN sayı kümesi aynı={ok_sayi}" + ("" if ok_ref is None else f", EN = {REF} hâli={ok_ref}"))
print("DİL DENETİMİ HATA:", hata); sys.exit(1 if hata else 0)
