#!/usr/bin/env python3
"""Üretilen bölme ve gürültü dosyalarının SHA-256'larını beklenen manifestle karşılaştırır (fark 0 olmalı)."""
import hashlib, json, sys
from pathlib import Path
W = Path(__file__).resolve().parents[1] / "ws" / "data"
B = json.loads((W / "data_manifest.beklenen.json").read_text())
fark = 0
for ad, k in B["gurultu"]["kosullar"].items():
    h = hashlib.sha256((W / "noisy" / f"{ad}.npz").read_bytes()).hexdigest()
    if h != k["npz_sha256"]: fark += 1; print("FARK", ad)
h = hashlib.sha256((W / "splits" / "split_seed0.json").read_bytes()).hexdigest()
if h != "0ecbe5a275aa6bc0075e06cb2369f2dc329ecb7055778c5aa6d7bbcff89c6e62": fark += 1; print("FARK split")
print(f"veri denetimi: {len(B['gurultu']['kosullar'])} gürültü dosyası + bölme, fark {fark}"); sys.exit(1 if fark else 0)
