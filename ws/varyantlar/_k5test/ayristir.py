#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ayristir.py — K5 grup koşumundan TEK seed'in sonucunu kosum.py'nin damgaladığı seed-bazlı run dizinine taşır (CPU, <2 s).
Eğitim/değerlendirme YAPMAZ; yalnız dosya kopyalar ve tutarlılık denetler. Böylece leaderboard.py / beklenti_kontrol.py
seed bazlı okur ve her seed'in .done damgasını yine kosum.py yazar.

  python varyantlar/_k5test/ayristir.py --yontem h02-relabel --kosul sym40 --seed 0 --run-dir {RUN_DIR}

Grup dizini RUN_DIR'in kardeşleri arasında aranır: config.json varyantı "grup-<yontem>-<kosul>-test" olan ve
s<seed>/K5_TAMAM.json taşıyan dizin TAM OLARAK BİR tane olmalı (0 → rc 2 sonuç yok; >1 → rc 3: aynı seed test'te iki kez
değerlendirilmiş, makalede beyan gerekir). Grup dizininin kosum.py damgası (.done) yoksa rc 4.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yontem", required=True); ap.add_argument("--kosul", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", default=os.environ.get("RUN_DIR"))
    a = ap.parse_args()
    if not a.run_dir:
        ap.error("--run-dir (veya RUN_DIR) zorunlu")
    rd = Path(a.run_dir).resolve()
    runs = rd.parent
    grup_varyant = f"grup-{a.yontem}-{a.kosul}-test"
    aday = []
    for d in runs.iterdir():
        if not d.is_dir() or d == rd or not (d / "config.json").exists():
            continue
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        if c.get("varyant") == grup_varyant and (d / f"s{a.seed}" / "K5_TAMAM.json").exists():
            aday.append(d)
    if not aday:
        print(f"HATA: {grup_varyant} için s{a.seed}/K5_TAMAM.json taşıyan grup yok (seed tamamlanmamış)")
        return 2
    if len(aday) > 1:
        print(f"HATA: s{a.seed} birden fazla grupta değerlendirilmiş: {[d.name for d in aday]} — test BİR KEZ ihlali, beyan")
        return 3
    g = aday[0]
    if not (g / ".done").exists():
        print(f"HATA: grup {g.name} damgasız (.done yok)")
        return 4
    grup_done = json.loads((g / ".done").read_text(encoding="utf-8"))
    kb = json.loads((g / "k5_grup.json").read_text(encoding="utf-8"))
    assert kb["yontem"] == a.yontem and kb["kosul"] == a.kosul and a.seed in kb["seedler"], kb
    sd = g / f"s{a.seed}"
    tamam = json.loads((sd / "K5_TAMAM.json").read_text(encoding="utf-8"))
    assert tamam["seed"] == a.seed
    assert sha256(sd / "metrics.json") == tamam["metrics_sha256"], "metrics.json K5_TAMAM sonrası değişmiş"
    m = json.loads((sd / "metrics.json").read_text(encoding="utf-8"))
    b = json.loads((sd / "kosum_bilgi.json").read_text(encoding="utf-8"))
    assert int(m["seed"]) == a.seed and b["kosul"] == a.kosul and b["mod"] == "gurultu"
    assert "test_acc" in m and "val_acc" in m
    if a.yontem != "baseline":
        assert m.get("varyant_kodu") == a.yontem, (m.get("varyant_kodu"), a.yontem)
    m["k5_grup_run_id"] = g.name
    m["k5_grup_rc"] = grup_done.get("rc")
    for ad in ("kosum_bilgi.json", "preds_test.npz", "egri.json"):
        if (sd / ad).exists():
            shutil.copy2(sd / ad, rd / ad)
    (rd / "k5_kaynak.json").write_text(json.dumps({"grup_run_id": g.name, "seed_dizini": str(sd),
                                                   "kaynak_metrics_sha256": tamam["metrics_sha256"],
                                                   "grup_rc": grup_done.get("rc")}, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    tmp = rd / "metrics.json.tmp"
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, rd / "metrics.json")
    print(f"[ayristir] {a.yontem}-{a.kosul}-test s{a.seed} ← {g.name}: val_acc={m['val_acc']:.4f} (test anahtarları taşındı)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
