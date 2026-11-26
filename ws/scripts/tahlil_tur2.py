#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tur 2 tahlilimod 2): H04, H05, D01 + tur 1 ile birleşik leaderboard. CPU, test setine dokunmaz.
Çıktı: sonuclar/leaderboard-tur2.csv, sonuclar/leaderboard-birlesik.csv (aynı içerik; birleşik ad K5 için) + stdout özet.
  env/.venv/bin/python scripts/tahlil_tur2.py --ws .
Seed kuralı (D01 kartı): tüm kart kararları ve GO seed {0..4} ile sabit. sym0 s5–9 yalnız D01 bölümünde.
Temiz etiket/maske yalnız değerlendirici tarafı mekanizma tablosunda (eğitimden sonra) kullanılır.
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hata_analizi as HA  # noqa: E402

GO_K = ["sym20", "sym40", "asym20", "asym40"]
KOS = ["sym0"] + GO_K
VAR = ["baseline", "h01-ls0", "h02-relabel", "h03-fwdT", "h04-cleanlab", "h05-softrelabel"]
TUR = {"baseline": 0, "h01-ls0": 1, "h02-relabel": 1, "h03-fwdT": 1, "h04-cleanlab": 2, "h05-softrelabel": 2}
TAVAN = 0.9386
S5 = range(5)


def kosum(ws, v, k, s):
    c = [d for d in sorted(glob.glob(os.path.join(ws, f"runs/*_{v}-{k}_s{s}")))
         if os.path.basename(d).split("_", 1)[1].startswith(v)]  # duman-/onucus- önekleri burada elenir
    assert len(c) <= 1, c
    return c[0] if c else None


def kars(x, y):
    d = x - y
    return dict(d=100 * d.mean(), sd=100 * d.std(ddof=1), p_es=stats.ttest_rel(x, y).pvalue,
                p_w=stats.ttest_ind(x, y, equal_var=False).pvalue, ust=int((d > 0).sum()), n=len(d))


def fmt(c):
    return f"{c['d']:+.2f}±{c['sd']:.2f} (p_eş {c['p_es']:.2g} / p_W {c['p_w']:.2g}; üst {c['ust']}/{c['n']})"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ws", default="."); a = ap.parse_args()
    ws = os.path.abspath(a.ws)
    y50 = HA.temiz_etiketler(ws)
    sp = json.load(open(os.path.join(ws, "data/splits/split_seed0.json")))
    y_tr = y50[np.asarray(sp["train_idx"])]; y_va = y50[np.asarray(sp["val_idx"])]

    R = {}
    hucre = [(v, k, s) for v in VAR for k in KOS for s in S5]
    hucre += [(v, "sym0", s) for v in ("baseline", "h02-relabel") for s in range(5, 10)]  # D01
    for (v, k, s) in hucre:
        d = kosum(ws, v, k, s)
        if d is None:
            continue
        m = json.load(open(os.path.join(d, "metrics.json")))
        assert not any(x.startswith("test") for x in m), d
        P = np.load(os.path.join(d, "preds.npz"))
        pv = P["val_tta2"].argmax(1)
        acc = float((pv == y_va).mean())
        assert abs(acc - m["val_acc"]) < 6e-4, (d, acc, m["val_acc"])
        r = dict(run_id=os.path.basename(d), val_acc=m["val_acc"], val_noisy_acc=m["val_noisy_acc"],
                 ece=HA.ece(P["val_tta2"], y_va), train_fit_noisy=m.get("train_fit_noisy", float("nan")),
                 egitim_sn=m.get("egitim_sure_sn"), surec_sn=m.get("surec_duvar_sn", float("nan")),
                 alg_sn=m.get("toplam_algoritmik_egitim_sn", float("nan")), adim=m.get("adim_sayisi"),
                 vt=P["val_tta2"].astype(np.float32), tr_arg=P["train_tta2"].argmax(1))
        r["kacak_ort5"] = float(np.mean([(pv[y_va == a_] == b_).mean() for a_, b_ in HA.CIFTLER.values()]))
        r["cat"] = float((pv[y_va == 3] == 3).mean()); r["dog"] = float((pv[y_va == 5] == 5).mean())
        if "ece_val_tta2" in m:
            assert abs(m["ece_val_tta2"] - r["ece"]) < 1e-3, (d, m["ece_val_tta2"], r["ece"])
        N = np.load(os.path.join(ws, f"data/noisy/{k}_s{s}.npz"))
        yn = N["train_noisy"]; gur = yn != y_tr
        if v in ("h02-relabel", "h05-softrelabel"):
            par = kosum(ws, "baseline", k, s)
            rel = np.load(os.path.join(par, "preds.npz"))["train_tta2"].argmax(1)
            r.update(rel_degisen=float((rel != yn).mean()), rel_gurultu=float((rel != y_tr).mean()),
                     duzeltilen=int((gur & (rel == y_tr)).sum()), bozulan=int((~gur & (rel != y_tr)).sum()),
                     kalan=int((gur & (rel == yn)).sum()), yy=int((gur & (rel != y_tr) & (rel != yn)).sum()),
                     n_egitim=45000, n_yanlis_egitim=int((rel != y_tr).sum()))
            boz = ~gur & (rel != y_tr)
            r["ogr_boz_dogru"] = float((r["tr_arg"][boz] == y_tr[boz]).mean()) if boz.any() else float("nan")
            r["ogr_ogrt_uyusmazlik"] = float((r["tr_arg"] != rel).mean())
            if v == "h02-relabel":
                assert abs(r["rel_gurultu"] - m["relabel_gercek_gurultu_orani"]) < 1e-9
        if v == "h04-cleanlab":
            z = np.load(os.path.join(d, "katlar.npz")); b = z["bayrak"].astype(bool)
            assert int(b.sum()) == m["cl_bayrak_sayisi"]
            kal = ~b
            r.update(bayrak=int(b.sum()), bayrak_oran=float(b.mean()), n_kalan=int(kal.sum()),
                     prec=float(gur[b].mean()) if b.any() else float("nan"),
                     rec=float(b[gur].mean()) if gur.any() else float("nan"),
                     kalan_gur=float(gur[kal].mean()), atilan_dogru=int((b & ~gur).sum()),
                     atilan_gur=int((b & gur).sum()), n_egitim=int(kal.sum()), n_yanlis_egitim=int((kal & gur).sum()))
            assert abs(r["kalan_gur"] - m["kalan_gercek_gurultu_orani"]) < 1e-9
            # H02 değiştirdiği küme ile örtüşme (yöntem-tarafı: ebeveyn argmax ≠ gürültülü etiket)
            par = kosum(ws, "baseline", k, s)
            rel = np.load(os.path.join(par, "preds.npz"))["train_tta2"].argmax(1); deg = rel != yn
            r["jacc_h02"] = float((b & deg).sum() / max(1, (b | deg).sum()))
            r["b_in_deg"] = float(deg[b].mean()) if b.any() else float("nan")
            if k == "sym0":
                r["sym0_cift"] = {}
                Poos = np.load(os.path.join(d, "preds.npz"))["train_oos_tta2"].argmax(1)
                for i in np.flatnonzero(b):
                    key = f"{HA.SINIF[y_tr[i]]}->{HA.SINIF[Poos[i]]}"
                    r["sym0_cift"][key] = r["sym0_cift"].get(key, 0) + 1
                r["sym0_boz_ortusme"] = int((b & deg).sum())
        if v == "baseline":
            r.update(n_egitim=45000, n_yanlis_egitim=int(gur.sum()))
        R[(v, k, s)] = r

    def vek(v, k, key="val_acc", ss=S5):
        return np.array([R[(v, k, s)][key] for s in ss])

    def tam(v, ks=KOS):
        return all((v, k, s) in R for k in ks for s in S5)

    def go(v, key="val_acc"):
        return np.mean([vek(v, k, key) for k in GO_K], axis=0)

    # ---------- CSV (birleşik) ----------
    rows = ["tur,varyant,kosul,seed,run_id,val_acc,val_noisy_acc,ece_val_tta2,train_fit_noisy,val_kacak_ort5,"
            "egitim_sure_sn,toplam_algoritmik_egitim_sn,adim_sayisi,n_egitim,egitim_gercek_gurultu,karar_kumesi"]
    for (v, k, s), r in sorted(R.items(), key=lambda x: (VAR.index(x[0][0]), KOS.index(x[0][1]), x[0][2])):
        ne, ny = r.get("n_egitim", ""), r.get("n_yanlis_egitim", None)
        eg = f"{ny / ne:.4f}" if ny is not None else ""
        alg = r["alg_sn"] if r["alg_sn"] == r["alg_sn"] else (2 * r["egitim_sn"] if v in ("h02-relabel", "h05-softrelabel") else r["egitim_sn"])
        rows.append(f"{TUR[v]},{v},{k},{s},{r['run_id']},{r['val_acc']:.4f},{r['val_noisy_acc']:.4f},{r['ece']:.4f},"
                    f"{r['train_fit_noisy']:.4f},{r['kacak_ort5']:.4f},{r['egitim_sn']:.3f},{alg:.3f},{r['adim']},{ne},{eg},"
                    f"{'karar(s0-4)' if s < 5 else 'D01-yalniz'}")
    for v in VAR:
        if tam(v, GO_K):
            g = go(v)
            for s in S5:
                rows.append(f"{TUR[v]},{v},GO,{s},-,{g[s]:.5f},,,,,,,,,,karar(s0-4)")
    for fn in ("leaderboard-tur2.csv", "leaderboard-birlesik.csv"):
        open(os.path.join(ws, "sonuclar", fn), "w").write("\n".join(rows) + "\n")
    print("CSV: sonuclar/leaderboard-tur2.csv, sonuclar/leaderboard-birlesik.csv;", len(rows) - 1, "satır")

    base = {k: vek("baseline", k) for k in KOS}; bgo = go("baseline")
    print(f"\nbaseline GO {bgo.mean():.4f}±{bgo.std(ddof=1):.4f}")
    # ---------- koşul tablosu ----------
    print("\n== Koşul tablosu (ort±std, n=5)")
    for k in KOS:
        line = f"{k:7s}"
        for v in VAR:
            if all((v, k, s) in R for s in S5):
                x = vek(v, k); line += f" | {v} {x.mean():.4f}±{x.std(ddof=1):.4f}"
        print(line)
    for v in VAR:
        if tam(v, GO_K):
            g = go(v); print(f"GO {v}: {g.mean():.4f}±{g.std(ddof=1):.4f}")

    # ---------- H04 ----------
    print("\n== H04 vs baseline (ebeveyn)")
    for k in KOS:
        x = vek("h04-cleanlab", k); c = kars(x, base[k])
        Rr = (x.mean() - base[k].mean()) / (base["sym0"].mean() - base[k].mean()) if k != "sym0" else float("nan")
        print(f"{k:7s} {x.mean():.4f}±{x.std(ddof=1):.4f} Δ {fmt(c)} R {Rr:+.2f} max {x.max():.4f}")
    c = kars(go("h04-cleanlab"), bgo); print(f"GO      Δ {fmt(c)}")
    print("== H04 vs H02 (ikincil)")
    for k in KOS:
        print(f"{k:7s} Δ {fmt(kars(vek('h04-cleanlab', k), vek('h02-relabel', k)))}")
    print(f"GO      Δ {fmt(kars(go('h04-cleanlab'), go('h02-relabel')))}")
    print("== H04 ikincil")
    for k in KOS:
        g = lambda key, v="h04-cleanlab": np.mean([R[(v, k, s)][key] for s in S5])
        gs = lambda key, v="h04-cleanlab": np.std([R[(v, k, s)][key] for s in S5], ddof=1)
        print(f"{k:7s} bayrak {g('bayrak'):.0f}±{gs('bayrak'):.0f} ({g('bayrak_oran'):.4f}) n_kalan {g('n_kalan'):.0f} adim {g('adim'):.0f} "
              f"P {g('prec'):.3f} R {g('rec'):.3f} kalan_gür {g('kalan_gur'):.4f} atılan_doğru {g('atilan_dogru'):.0f} atılan_gür {g('atilan_gur'):.0f} "
              f"| ECE {vek('baseline', k, 'ece').mean():.3f}→{g('ece'):.3f} (H02 {vek('h02-relabel', k, 'ece').mean():.3f}) "
              f"| noisyval {vek('baseline', k, 'val_noisy_acc').mean():.4f}→{g('val_noisy_acc'):.4f} "
              f"| kaçak {vek('baseline', k, 'kacak_ort5').mean():.3f}→{g('kacak_ort5'):.3f} (H02 {vek('h02-relabel', k, 'kacak_ort5').mean():.3f}) "
              f"| cat {g('cat'):.3f} dog {g('dog'):.3f} | son eğitim {g('egitim_sn'):.1f}s alg {g('alg_sn'):.1f}s süreç {g('surec_sn'):.0f}s "
              f"| jacc(H02 değişen) {g('jacc_h02'):.3f} bayrak∈H02değişen {g('b_in_deg'):.3f}")
    eg = go("h04-cleanlab", "ece"); print(f"GO-ECE baseline {go('baseline', 'ece').mean():.3f} H02 {go('h02-relabel', 'ece').mean():.3f} H04 {eg.mean():.3f}")
    nv = go("h04-cleanlab", "val_noisy_acc"); nb = go("baseline", "val_noisy_acc")
    print(f"GO-gürültülü-val {nb.mean():.4f}→{nv.mean():.4f} (p_es {stats.ttest_rel(nv, nb).pvalue:.2g}); H02 {go('h02-relabel', 'val_noisy_acc').mean():.4f}")
    cift = {}
    for s in S5:
        for kk, n in R[("h04-cleanlab", "sym0", s)]["sym0_cift"].items():
            cift[kk] = cift.get(kk, 0) + n
    print("sym0 bayrak çiftleri (gerçek->OOS argmax, 5 seed toplamı, ilk 8):", sorted(cift.items(), key=lambda x: -x[1])[:8])
    print("sym0 bayrak∩H02 bozulan:", [R[("h04-cleanlab", "sym0", s)]["sym0_boz_ortusme"] for s in S5],
          "H02 bozulan:", [R[("h02-relabel", "sym0", s)]["bozulan"] for s in S5])

    # ---------- mekanizma: eğitim kümesi kalan gürültü H04 vs H02 vs baseline ----------
    print("\n== Mekanizma: son eğitim kümesi (ort, 5 seed) — n_eğitim, yanlış etiketli sayı, gerçek gürültü, doğru etiketli sayı")
    for k in KOS:
        out = []
        for v in ("baseline", "h02-relabel", "h04-cleanlab", "h05-softrelabel"):
            if not all((v, k, s) in R for s in S5):
                continue
            ne = np.mean([R[(v, k, s)]["n_egitim"] for s in S5]); ny = np.mean([R[(v, k, s)]["n_yanlis_egitim"] for s in S5])
            out.append(f"{v}: n {ne:.0f} yanlış {ny:.0f} gür {ny / ne:.4f} doğru {ne - ny:.0f}")
        print(f"{k:7s} " + " | ".join(out))
    if True:
        # seed başına H04-H02 farkı ile kalan gürültü farkı ilişkisi (koşul içi; betimleyici)
        for k in GO_K:
            dacc = 100 * (vek("h04-cleanlab", k) - vek("h02-relabel", k))
            dg = 100 * (vek("h04-cleanlab", k, "kalan_gur") - vek("h02-relabel", k, "rel_gurultu"))
            print(f"  {k}: Δacc(H04−H02) {np.round(dacc, 2)} Δkalan_gür(puan) {np.round(dg, 2)}")

    # ---------- H05 ----------
    print("\n== H05")
    for k in ("sym0", "sym40"):
        x = vek("h05-softrelabel", k)
        print(f"{k:7s} {x.mean():.4f}±{x.std(ddof=1):.4f} (E) vs H02 {fmt(kars(x, vek('h02-relabel', k)))} | (B) vs baseline {fmt(kars(x, base[k]))} max {x.max():.4f}")
        g = lambda key, v="h05-softrelabel": np.array([R[(v, k, s)][key] for s in S5])
        print(f"        ECE base {vek('baseline', k, 'ece').mean():.3f} H02 {vek('h02-relabel', k, 'ece').mean():.3f} H05 {g('ece').mean():.3f}"
              f" | uyuşmazlık(ii) {np.round(g('ogr_ogrt_uyusmazlik'), 4)} (H02 öğrenci {np.round(g('ogr_ogrt_uyusmazlik', 'h02-relabel'), 4)})"
              f" | öğretmen-bozduğu: n {g('bozulan')} öğrenci doğru H05 {np.round(g('ogr_boz_dogru'), 4)} H02 {np.round(g('ogr_boz_dogru', 'h02-relabel'), 4)}"
              f" | noisyval {vek('baseline', k, 'val_noisy_acc').mean():.4f}/{vek('h02-relabel', k, 'val_noisy_acc').mean():.4f}/{g('val_noisy_acc').mean():.4f}")
        if k == "sym40":
            # öğrencinin train45k argmax'ının gerçek sınıf oranı (gürültülü alt küme)
            for v in ("baseline", "h02-relabel", "h05-softrelabel"):
                vals = []
                for s in S5:
                    yn = np.load(os.path.join(ws, f"data/noisy/{k}_s{s}.npz"))["train_noisy"]; gm = yn != y_tr
                    vals.append((R[(v, k, s)]["tr_arg"][gm] == y_tr[gm]).mean())
                print(f"        sym40 gürültülü alt kümede öğrenci gerçek-sınıf oranı {v}: {np.mean(vals):.4f}")
            # val olasılıklarının ortalama max güveni
            for v in ("baseline", "h02-relabel", "h05-softrelabel"):
                print(f"        sym40 val p_max ort {v}: {np.mean([R[(v, k, s)]['vt'].max(1).mean() for s in S5]):.3f}")

    # ---------- D01 ----------
    print("\n== D01 (sym0, H02 − baseline)")
    b10 = vek("baseline", "sym0", ss=range(10)); h10 = vek("h02-relabel", "sym0", ss=range(10)); d10 = 100 * (h10 - b10)
    t9 = stats.t.ppf(0.975, 9); t4 = stats.t.ppf(0.975, 4)
    print("seed başına Δ:", np.round(d10, 2))
    se = d10.std(ddof=1) / np.sqrt(10)
    print(f"n=10: {d10.mean():+.3f}±{d10.std(ddof=1):.3f} GA [{d10.mean() - t9 * se:+.3f}, {d10.mean() + t9 * se:+.3f}] "
          f"p_eş {stats.ttest_rel(h10, b10).pvalue:.3g} p_W {stats.ttest_ind(h10, b10, equal_var=False).pvalue:.3g}")
    d5 = d10[5:]; se5 = d5.std(ddof=1) / np.sqrt(5)
    print(f"s5–9: {d5.mean():+.3f}±{d5.std(ddof=1):.3f} GA [{d5.mean() - t4 * se5:+.3f}, {d5.mean() + t4 * se5:+.3f}]")
    print(f"doz-yanıt H0 Δ=−0.11: t {stats.ttest_1samp(d10, -0.11).statistic:.3f} p {stats.ttest_1samp(d10, -0.11).pvalue:.3g}")
    print(f"baseline sym0 s5–9 ort {b10[5:].mean():.4f} (bant 0.9356±0.0044) s0–9 {b10.mean():.4f}±{b10.std(ddof=1):.4f}; "
          f"H02 s0–9 {h10.mean():.4f}±{h10.std(ddof=1):.4f}")
    print("H02 s5–9 bozulan:", [R[("h02-relabel", "sym0", s)]["bozulan"] for s in range(5, 10)],
          "değişen oran:", [round(R[("h02-relabel", "sym0", s)]["rel_degisen"], 4) for s in range(5, 10)])
    print(f"ECE sym0 n=10 baseline {vek('baseline', 'sym0', 'ece', range(10)).mean():.3f} H02 {vek('h02-relabel', 'sym0', 'ece', range(10)).mean():.3f}")
    # R5 bit-bit
    bit = []
    for v in ("baseline", "h02-relabel"):
        for s in range(5, 10):
            for s2 in range(5):
                if np.array_equal(R[(v, "sym0", s)]["vt"], R[(v, "sym0", s2)]["vt"]):
                    bit.append((v, s, s2))
    print("bit-bit aynı (yeni vs eski seed):", bit)
    # sym0 npz eşitliği
    z0 = np.load(os.path.join(ws, "data/noisy/sym0_s0.npz"))
    print("sym0 npz s5–9 == s0:", all(np.array_equal(np.load(os.path.join(ws, f"data/noisy/sym0_s{s}.npz"))["train_noisy"], z0["train_noisy"])
                                     and np.array_equal(np.load(os.path.join(ws, f"data/noisy/sym0_s{s}.npz"))["val_noisy"], z0["val_noisy"]) for s in range(5, 10)))
    print("D01 sınıf acc (n=10) cat/dog/bird/airplane: baseline",
          [round(float(np.mean([(R[('baseline', 'sym0', s)]['vt'].argmax(1)[y_va == c] == c).mean() for s in range(10)])), 4) for c in (3, 5, 2, 0)],
          "H02", [round(float(np.mean([(R[('h02-relabel', 'sym0', s)]['vt'].argmax(1)[y_va == c] == c).mean() for s in range(10)])), 4) for c in (3, 5, 2, 0)])

    # ---------- bayraklar ----------
    mx = max((r["val_acc"], key) for key, r in R.items() if key[1] != "sym0")
    print(f"\nη>0 max temiz-val: {mx} (tavan {TAVAN}); sym0 max: {max(r['val_acc'] for key, r in R.items() if key[1] == 'sym0'):.4f}")
    bit2 = []
    for v in ("h04-cleanlab", "h05-softrelabel"):
        for k in KOS:
            for s in S5:
                if (v, k, s) in R:
                    par = "h02-relabel" if v == "h05-softrelabel" else "baseline"
                    if np.array_equal(R[(v, k, s)]["vt"], R[(par, k, s)]["vt"]):
                        bit2.append((v, k, s))
    print("ebeveynle bit-bit aynı varyant koşumu:", bit2)
    print("koşum sayısı:", {v: sum(1 for key in R if key[0] == v) for v in VAR})
    tot = 0.0; n = 0; eksik = []
    for d in sorted(glob.glob(os.path.join(ws, "runs/2026*"))):
        fp = os.path.join(d, ".done")
        if os.path.exists(fp):
            tot += json.load(open(fp)).get("sure_sn", 0.0); n += 1
        else:
            eksik.append(os.path.basename(d))
    t2 = sum(json.load(open(os.path.join(d, ".done"))).get("sure_sn", 0.0) for d in sorted(glob.glob(os.path.join(ws, "runs/2026*")))
             if os.path.basename(d) >= "20261009-0257" and os.path.exists(os.path.join(d, ".done")))
    print(f"bütçe: {n} koşum .done sure_sn toplamı {tot / 3600:.3f} GPU-sa; tur 2 (02:57 sonrası) {t2 / 3600:.3f}; .done yok: {eksik}")


if __name__ == "__main__":
    main()
