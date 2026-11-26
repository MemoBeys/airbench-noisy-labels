#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tur 1 tahlilimod 2). CPU, test setine dokunmaz.
Çıktı: sonuclar/leaderboard-tur1.csv + stdout'a özet (tahlil-tur1.md için).
  env/.venv/bin/python scripts/tahlil_tur1.py --ws .
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hata_analizi as HA  # noqa: E402

GO_K = ["sym20", "sym40", "asym20", "asym40"]
KOS = ["sym0"] + GO_K
VAR = ["baseline", "h01-ls0", "h02-relabel", "h03-fwdT"]
TAVAN = 0.9386


def kosum(ws, v, k, s):
    c = [d for d in sorted(glob.glob(os.path.join(ws, f"runs/*_{v}-{k}_s{s}")))
         if "/duman-" not in d and "/onucus-" not in d and os.path.basename(d).split("_", 1)[1].startswith(v)]
    return c[-1] if c else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ws", default="."); a = ap.parse_args()
    ws = os.path.abspath(a.ws)
    y50 = HA.temiz_etiketler(ws)
    sp = json.load(open(os.path.join(ws, "data/splits/split_seed0.json")))
    y_tr = y50[np.asarray(sp["train_idx"])]; y_va = y50[np.asarray(sp["val_idx"])]
    R = {}  # (v,k,s) -> dict
    for v in VAR:
        for k in KOS:
            for s in range(5):
                d = kosum(ws, v, k, s)
                if d is None:
                    continue
                m = json.load(open(os.path.join(d, "metrics.json")))
                P = np.load(os.path.join(d, "preds.npz"))
                assert any(x.startswith("test") for x in m) is False, d
                acc_chk = float((P["val_tta2"].argmax(1) == y_va).mean())
                assert abs(acc_chk - m["val_acc"]) < 6e-4, (d, acc_chk, m["val_acc"])
                r = dict(run_id=os.path.basename(d), val_acc=m["val_acc"], val_noisy_acc=m["val_noisy_acc"],
                         ece=HA.ece(P["val_tta2"], y_va), train_fit_noisy=m.get("train_fit_noisy", float("nan")),
                         egitim_sn=m.get("egitim_sure_sn"))
                pv = P["val_tta2"].argmax(1)
                r["kacak_ort5"] = float(np.mean([(pv[y_va == a_] == b_).mean() for a_, b_ in HA.CIFTLER.values()]))
                r["cat"] = float((pv[y_va == 3] == 3).mean()); r["dog"] = float((pv[y_va == 5] == 5).mean())
                if m.get("val_kacak_ort5") is not None:
                    assert abs(m["val_kacak_ort5"] - r["kacak_ort5"]) < 1e-9
                if v == "h02-relabel":
                    N = np.load(os.path.join(ws, f"data/noisy/{k}_s{s}.npz"))
                    yn = N["train_noisy"]
                    par = kosum(ws, "baseline", k, s)
                    rel = np.load(os.path.join(par, "preds.npz"))["train_tta2"].argmax(1)
                    r.update(rel_degisen=float((rel != yn).mean()), rel_gurultu=float((rel != y_tr).mean()),
                             ilk_gurultu=float((yn != y_tr).mean()),
                             duzeltilen=int(((yn != y_tr) & (rel == y_tr)).sum()),
                             bozulan=int(((yn == y_tr) & (rel != y_tr)).sum()),
                             yanlis_yanlis=int(((yn != y_tr) & (rel != y_tr) & (rel != yn)).sum()),
                             kalan=int(((yn != y_tr) & (rel == yn)).sum()))
                    assert abs(r["rel_gurultu"] - m["relabel_gercek_gurultu_orani"]) < 1e-9
                R[(v, k, s)] = r

    # CSV
    out = os.path.join(ws, "sonuclar/leaderboard-tur1.csv")
    with open(out, "w") as f:
        f.write("varyant,kosul,seed,run_id,val_acc,val_noisy_acc,ece_val_tta2,train_fit_noisy,val_kacak_ort5,egitim_sure_sn\n")
        for (v, k, s), r in sorted(R.items(), key=lambda x: (VAR.index(x[0][0]), KOS.index(x[0][1]), x[0][2])):
            f.write(f"{v},{k},{s},{r['run_id']},{r['val_acc']:.4f},{r['val_noisy_acc']:.4f},{r['ece']:.4f},"
                    f"{r['train_fit_noisy']:.4f},{r['kacak_ort5']:.4f},{r['egitim_sn']:.3f}\n")
        for v in VAR:
            if all((v, k, s) in R for k in GO_K for s in range(5)):
                for s in range(5):
                    go = np.mean([R[(v, k, s)]["val_acc"] for k in GO_K])
                    f.write(f"{v},GO,{s},-,{go:.5f},,,,,\n")
    print("CSV:", out)

    def vek(v, k, key="val_acc"):
        return np.array([R[(v, k, s)][key] for s in range(5)])

    def kars(x, y):
        d = x - y
        return dict(d=100 * d.mean(), sd=100 * d.std(ddof=1), p_es=stats.ttest_rel(x, y).pvalue,
                    p_w=stats.ttest_ind(x, y, equal_var=False).pvalue, ust=int((d > 0).sum()))

    base = {k: vek("baseline", k) for k in KOS}
    base_go = np.mean([base[k] for k in GO_K], axis=0)
    print(f"baseline GO {base_go.mean():.4f}±{base_go.std(ddof=1):.4f}")
    for v in VAR[1:]:
        print(f"\n=== {v}")
        for k in KOS:
            if not all((v, k, s) in R for s in range(5)):
                continue
            x = vek(v, k); c = kars(x, base[k])
            e1, e0 = vek(v, k, "ece"), vek("baseline", k, "ece")
            n1, n0 = vek(v, k, "val_noisy_acc"), vek("baseline", k, "val_noisy_acc")
            Rr = (x.mean() - base[k].mean()) / (base["sym0"].mean() - base[k].mean()) if k != "sym0" else float("nan")
            print(f"{k:7s} {x.mean():.4f}±{x.std(ddof=1):.4f} (ebeveyn {base[k].mean():.4f}±{base[k].std(ddof=1):.4f}) "
                  f"Δ {c['d']:+.2f}±{c['sd']:.2f} p_es {c['p_es']:.3g} p_W {c['p_w']:.3g} üst {c['ust']}/5 R {Rr:+.2f} "
                  f"max {x.max():.4f} | ECE {e0.mean():.3f}→{e1.mean():.3f} | noisyval {n0.mean():.4f}→{n1.mean():.4f} "
                  f"| kaçak {vek('baseline',k,'kacak_ort5').mean():.3f}→{vek(v,k,'kacak_ort5').mean():.3f} "
                  f"| fit_noisy {vek('baseline',k,'train_fit_noisy').mean():.3f}→{vek(v,k,'train_fit_noisy').mean():.3f} "
                  f"| cat {vek('baseline',k,'cat').mean():.3f}→{vek(v,k,'cat').mean():.3f} dog {vek('baseline',k,'dog').mean():.3f}→{vek(v,k,'dog').mean():.3f}")
            if v == "h02-relabel":
                g = lambda key: np.mean([R[(v, k, s)][key] for s in range(5)])
                print(f"        relabel: degisen {g('rel_degisen'):.4f} gerçek gürültü {g('ilk_gurultu'):.4f}→{g('rel_gurultu'):.4f} "
                      f"düzeltilen {g('duzeltilen'):.0f} bozulan(doğru→yanlış) {g('bozulan'):.0f} kalan(gürültü korundu) {g('kalan'):.0f} yanlış→başka yanlış {g('yanlis_yanlis'):.0f}")
        if all((v, k, s) in R for k in GO_K for s in range(5)):
            go = np.mean([vek(v, k) for k in GO_K], axis=0)
            c = kars(go, base_go)
            print(f"GO      {go.mean():.4f}±{go.std(ddof=1):.4f} Δ {c['d']:+.2f}±{c['sd']:.2f} p_es {c['p_es']:.3g} p_W {c['p_w']:.3g} üst {c['ust']}/5")
            if all((v, "sym0", s) in R for s in range(5)):
                gap_v = go - vek(v, "sym0"); gap_b = base_go - base["sym0"]
                c2 = kars(gap_v, gap_b)
                # ΔGap kart tanımı: (GO_v - sym0_v) - (GO_b - sym0_b); min = LS katkısı büyük. Burada boşluk negatif işaretli (GO - sym0)
                print(f"ΔGap(kart tanımı, GO−sym0 farkının farkı) {c2['d']:+.2f}±{c2['sd']:.2f} p_es {c2['p_es']:.3g} p_W {c2['p_w']:.3g}")
            ece_go = np.mean([vek(v, k, "ece") for k in GO_K], axis=0); ece_b = np.mean([vek("baseline", k, "ece") for k in GO_K], axis=0)
            nv = np.mean([vek(v, k, "val_noisy_acc") for k in GO_K], axis=0); nb = np.mean([vek("baseline", k, "val_noisy_acc") for k in GO_K], axis=0)
            print(f"GO-ECE {ece_b.mean():.3f}→{ece_go.mean():.3f}; GO-gürültülü-val {nb.mean():.4f}→{nv.mean():.4f} (p_es {stats.ttest_rel(nv, nb).pvalue:.3g})")
    mx = max((r["val_acc"], key) for key, r in R.items() if key[1] != "sym0")
    print(f"\nη>0 max temiz-val: {mx} (tavan {TAVAN})")

    # bütçe: tüm koşumlar (duman/onucus dahil) süreç duvar süresi
    tot = 0.0; n = 0; eksik = []
    for d in sorted(glob.glob(os.path.join(ws, "runs/2026*"))):
        fp = os.path.join(d, ".done")
        if os.path.exists(fp):
            tot += json.load(open(fp)).get("sure_sn", 0.0); n += 1
        else:
            eksik.append(os.path.basename(d))
    print(f"bütçe: {n} koşum .done sure_sn toplamı {tot:.0f} s = {tot/3600:.3f} GPU-sa; .done yok: {eksik}")


if __name__ == "__main__":
    main()
