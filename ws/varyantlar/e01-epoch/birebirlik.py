#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E01 birebirlik testi (CPU, saniyeler; GPU gerekmez, rakip ÇALIŞTIRILMAZ, yalnız derlenir).
 (1) E=8: kaynak_hazirla'nın verdiği metin disk dosyasıyla bayt-bayt aynı; derlenen kod nesnesi runpy'nin kendi
     _get_code_from_file çıktısıyla eşit (== ve marshal baytları).
 (2) E∈{16,32}: kaynak metinde tam bir satır değişir (difflib); modül düzeyindeki kod nesnelerinden YALNIZ `main`
     farklıdır, diğerleri (CifarNet, Muon, infer, CifarLoader, …) marshal-özdeştir; `main`'in sabitleri yeni E'yi içerir.
 (3) Diskteki rakip dosyası testten önce ve sonra aynı sha256; git status temiz (köprünün denetimiyle aynı).
Çıktı: varyantlar/e01-epoch/birebirlik.log"""
import difflib
import hashlib
import marshal
import runpy
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "_ortak"))
import kos as E01  # noqa: E402

R = E01.RAKIP
satir = [f"# E01 birebirlik — {datetime.now().isoformat(timespec='seconds')} — python {sys.version.split()[0]}"]
genel = True
sha_once = hashlib.sha256(R.read_bytes()).hexdigest()


def kodlar(code):
    return {c.co_name: c for c in code.co_consts if isinstance(c, types.CodeType)}


ref_code, _ = runpy._get_code_from_file("rakip_kos", str(R))
src8, b8 = E01.kaynak_hazirla(8)
c8 = E01.derle(src8)
ok1 = src8 == R.read_bytes() and c8 == ref_code and marshal.dumps(c8) == marshal.dumps(ref_code)
genel &= ok1
satir.append(f"[E=8] kaynak bayt-bayt disk ile AYNI: {src8 == R.read_bytes()}; derlenen kod == runpy kodu: {c8 == ref_code}; "
             f"marshal özdeş: {marshal.dumps(c8) == marshal.dumps(ref_code)} → {'BİREBİR' if ok1 else 'FARKLI'}")
satir.append(f"[E=8] literal eşleşme sayısı: {b8['e01_literal_eslesme']}; kaynak_ozdes={b8['e01_kaynak_ozdes']}")

K_ref = kodlar(ref_code)
for E in (16, 32):
    src, b = E01.kaynak_hazirla(E)
    c = E01.derle(src)
    fark = [l for l in difflib.unified_diff(R.read_text().splitlines(), src.decode().splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    K = kodlar(c)
    ayni = sorted(n for n in K_ref if n in K and marshal.dumps(K[n]) == marshal.dumps(K_ref[n]))
    farkli = sorted(n for n in K_ref if n not in K or marshal.dumps(K[n]) != marshal.dumps(K_ref[n]))
    ok = (len(fark) == 2 and farkli == ["main"] and set(K) == set(K_ref) and E in K["main"].co_consts
          and b["e01_literal_eslesme"] == 1 and b["e01_kaynak_ozdes"] == 0)
    genel &= ok
    satir += [f"[E={E}] değişen satırlar: {fark}",
              f"[E={E}] modül kod nesneleri: {len(K_ref)}; farklı: {farkli}; özdeş: {len(ayni)} ({', '.join(ayni)})",
              f"[E={E}] main sabitlerinde {E}: {E in K['main'].co_consts}; derlenen sha256 {b['e01_derlenen_sha256'][:16]}… "
              f"→ {'TEK DEĞİŞİKLİK' if ok else 'BEKLENMEYEN FARK'}"]

sha_sonra = hashlib.sha256(R.read_bytes()).hexdigest()
kirli = subprocess.run(["git", "-C", str(R.parent), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
ok3 = sha_once == sha_sonra and not kirli
genel &= ok3
satir.append(f"[disk] rakip sha256 önce=sonra={sha_sonra[:16]}…: {sha_once == sha_sonra}; git status temiz: {not kirli}")
satir.append(f"SONUÇ: {'BİREBİR' if genel else 'BAŞARISIZ'}")
(HERE / "birebirlik.log").write_text("\n".join(satir) + "\n", encoding="utf-8")
print("\n".join(satir)); sys.exit(0 if genel else 1)
