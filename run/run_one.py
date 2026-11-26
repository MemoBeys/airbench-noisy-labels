#!/usr/bin/env python3
"""Tek koşum sarmalayıcısı: ws/runs/<zaman>_<varyant>_s<seed>/ açar, config.json yazar, komutu ({RUN_DIR} yerine konur) koşturur,
stdout'u stdout.log'a yazar, bitişte .done = {"rc": ..} damgası bırakır. Analiz betikleri yalnız config/metrics/.done okur.
Kullanım: python run/run_one.py --varyant baseline-sym40 --seed 0 [--ebeveyn baseline-sym40_s0] -- python scripts/rakip_kos.py ..."""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path
WS = Path(__file__).resolve().parents[1] / "ws"
ap = argparse.ArgumentParser(); ap.add_argument("--varyant", required=True); ap.add_argument("--seed", required=True)
ap.add_argument("--ebeveyn", default=None); ap.add_argument("komut", nargs=argparse.REMAINDER)
a = ap.parse_args(); kom = a.komut[1:] if a.komut[:1] == ["--"] else a.komut
eb = None
if a.ebeveyn:
    L = sorted(WS.glob(f"runs/*_{a.ebeveyn}")); assert len(L) == 1, f"ebeveyn çözülemedi: {a.ebeveyn}"; eb = L[0].name
rd = WS / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}_{a.varyant}_s{a.seed}"; rd.mkdir(parents=True)
kom = [x.replace("{RUN_DIR}", str(rd)) for x in kom]
(rd / "config.json").write_text(json.dumps({"varyant": a.varyant, "seed": a.seed, "ebeveyn": eb, "komut": kom}, indent=1))
t0 = time.time()
with open(rd / "stdout.log", "w") as log:
    rc = subprocess.run(kom, cwd=WS, stdout=log, stderr=subprocess.STDOUT).returncode
if rc == 0 and not (rd / "metrics.json").exists(): rc = 99
(rd / ".done").write_text(json.dumps({"rc": rc, "sure_sn": round(time.time() - t0, 1)}))
print(rd.name, "rc", rc); sys.exit(rc)
