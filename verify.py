#!/usr/bin/env python3
"""Yeniden üretilen çıktıları makaledeki değerlerle karşılaştırır; fark 0 değilse çıkış kodu 1."""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parent; PA = R / "paper_analysis"; E = R / "expected"; hata = 0
A = json.loads((PA / "analiz/stats_audit_out.json").read_text())
o = A["ozet"]; print(f"[iddialar] {o['esit']}/{o['iddia']} eşit"); hata += o["fark"]
def sayi(s): return re.findall(r"-?\d+(?:\.\d+)?", "\n".join(l for l in s.splitlines() if not l.startswith("#")))
for f in sorted(E.glob("fig_*.dat")):
    y = PA / "figures/data" / f.name[4:]
    ok = y.exists() and sayi(y.read_text()) == sayi(f.read_text()); hata += not ok
    print(f"[şekil verisi] {f.name[4:]}: {'aynı' if ok else 'FARK'}")
for ad, y in (("fig_f0_hero.json", PA / "figures/data/f0_hero.json"), ("n01_sonuc.json", PA / "analiz/n01_sonuc.json")):
    a, b = json.loads((E / ad).read_text()), json.loads(y.read_text())
    a.pop("kosumlar", None); b.pop("kosumlar", None)
    ok = sayi(json.dumps(a, sort_keys=True)) == sayi(json.dumps(b, sort_keys=True)); hata += not ok
    print(f"[json] {ad}: {'aynı' if ok else 'FARK'}")
tk = PA / "evidence/scripts/tablo_karsilastir.py"
if tk.exists():
    import subprocess
    rc = subprocess.run([sys.executable, str(tk)], cwd=PA).returncode; hata += rc != 0
    print(f"[tablolar] tablo_karsilastir.py rc={rc}")
print("DOĞRULAMA HATA:", hata); sys.exit(1 if hata else 0)
