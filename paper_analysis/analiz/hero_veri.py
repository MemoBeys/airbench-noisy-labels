#!/usr/bin/env python3
"""Hero Şekil 1 verisi, ham koşumlardan (deney_workspace/.../runs). Çıktı: figures/data/f0_hero.json
- H02 karar oranları sym40, 5 tohum: gürültülü etiketlerde düzeltti/kaçırdı/başka yanlış sınıfa çevirdi, temiz etiketlerde bozdu.
  relabel = argmax(preds.npz['train_tta2']) (H02 kartı); tohum 0 nitel_sayim.csv ile birebir doğrulanır.
- Eşit hesap paneli: val5k val_acc (TTA2), sym40 ve asym40 tohum başına ortalaması; temel (8 ep), E01 16 ep, H02, H04.
  Maliyet κ: temel 1, 16 epoch 2 (adım 352/176), H02 2, H04 = MAL-H04-{sym40,asym40}-kat ortalaması (evidence.json)."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, torch
WS = Path(os.environ.get("DENEY_WS", Path(__file__).resolve().parents[2] / "ws"))
M = Path(__file__).resolve().parents[1]  # paper_analysis/
def tek(p):
    L = [x for x in glob.glob(str(WS / "runs" / p)) if "-test_" not in x]; assert len(L) == 1, (p, L); return Path(L[0])
split = json.loads((WS / "data/splits/split_seed0.json").read_text()); tr = np.asarray(split["train_idx"])
temiz = torch.load(WS / "data/cifar10/train.pt", map_location="cpu", weights_only=True)["labels"].numpy()[tr]
O = {"oranlar": {}, "esit": {}}
say = {k: [] for k in ("duzeltti", "kacirdi", "yanlis_cevirdi", "bozdu", "n_gurultulu", "n_temiz")}
for s in range(5):
    with np.load(tek(f"*_baseline-sym40_s{s}") / "preds.npz") as z: rl = z["train_tta2"].argmax(1)
    with np.load(WS / f"data/noisy/sym40_s{s}.npz") as z: yn, m = z["train_noisy"], z["train_mask"].astype(bool)
    say["duzeltti"].append(int(((rl == temiz) & m).sum())); say["kacirdi"].append(int(((rl == yn) & m).sum()))
    say["yanlis_cevirdi"].append(int(((rl != temiz) & (rl != yn) & m).sum())); say["bozdu"].append(int(((rl != temiz) & ~m).sum()))
    say["n_gurultulu"].append(int(m.sum())); say["n_temiz"].append(int((~m).sum()))
assert (say["duzeltti"][0], say["kacirdi"][0], say["bozdu"][0]) == (15341, 922, 1108), "tohum 0 nitel_sayim ile uyuşmuyor"
g, t = np.array(say["n_gurultulu"]), np.array(say["n_temiz"])
O["oranlar"] = {"sayimlar": say, "duzeltti": float(np.mean(np.array(say["duzeltti"]) / g)),
                "kacirdi": float(np.mean(np.array(say["kacirdi"]) / g)), "bozdu": float(np.mean(np.array(say["bozdu"]) / t))}
ev = {k["id"]: k for k in json.load(open(M / "evidence/evidence.json"))["kayitlar"]}
kap = {"temel": 1.0, "16 epoch": 2.0, "H02": 2.0,
       "H04": (ev["MAL-H04-sym40-kat"]["deger"] + ev["MAL-H04-asym40-kat"]["deger"]) / 2}
desen = {"temel": "*_baseline-{k}_s{s}", "16 epoch": "*_e01-ep16-{k}_s{s}", "H02": "*_h02-relabel-{k}_s{s}",
         "H04": "*_h04-cleanlab-{k}_s{s}"}
for ad, d in desen.items():
    v = [np.mean([json.load(open(tek(d.format(k=k, s=s)) / "metrics.json"))["val_acc"] for k in ("sym40", "asym40")]) * 100
         for s in range(5)]
    from scipy import stats
    O["esit"][ad] = {"kat": kap[ad], "tohumlar": v, "ort": float(np.mean(v)),
                     "ga": float(stats.t.ppf(0.975, 4) * np.std(v, ddof=1) / np.sqrt(5))}
# makaledeki eşit-maliyet farklarıyla çapraz kontrol (H02 − 16 epoch: sym40 4.02, asym40 6.67)
for k, bek in (("sym40", 4.02), ("asym40", 6.67)):
    f = np.mean([json.load(open(tek(f"*_h02-relabel-{k}_s{s}") / "metrics.json"))["val_acc"] for s in range(5)]) - \
        np.mean([json.load(open(tek(f"*_e01-ep16-{k}_s{s}") / "metrics.json"))["val_acc"] for s in range(5)])
    assert abs(round(f * 100, 2) - bek) < 0.006, (k, f * 100, bek)
(M / "figures/data/f0_hero.json").write_text(json.dumps(O, ensure_ascii=False, indent=1))
print(json.dumps({"oranlar": {k: round(v * 100, 3) for k, v in O["oranlar"].items() if k != "sayimlar"},
                  "esit": {k: (v["kat"], round(v["ort"], 3), round(v["ga"], 3)) for k, v in O["esit"].items()}}, ensure_ascii=False))
