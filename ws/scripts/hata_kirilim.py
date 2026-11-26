"""
# hata_kirilim.py — hata_analizi.py'nin varyant-parametrik kopyası (K6 kontrol listesi: kazanan için yeniden koşulur).
# Çıktılar: sonuclar/hata-kirilim-<varyant>.csv, hata-analizi-ozet-<varyant>.json. Baseline çıktıları değişmez.
K3.5 hata analizi — airbench94_muon baseline'ı x 6 gürültü koşulu x 5 seed.

Kullanım (WS kökünden):  env/.venv/bin/python -I scripts/hata_analizi.py --ws . [--varyant baseline]
Çıktılar: sonuclar/hata-kirilim.csv (uzun biçim: kosul,seed,olcu,deger) ve
          sonuclar/hata-analizi-ozet.json (koşul-düzeyi özet; hata-analizi.md bu sayılardan yazıldı).
TEST setine dokunmaz: yalnız preds.npz (val5k + train45k), egri.json, metrics.json, .done,
data/noisy/*.npz (mask/gürültülü etiket; değerlendirici erişimi) ve train.pt temiz etiketleri (train/val indeksleri).
K5'te kazanan varyant için --varyant <ad> ile aynı betik koşar (önce/sonra).
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

KOSULLAR = ["sym0", "sym10", "sym20", "sym40", "asym20", "asym40"]
SINIF = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
# Patrini çiftleri: kaynak -> hedef
CIFTLER = {"truck>automobile": (9, 1), "bird>airplane": (2, 0), "deer>horse": (4, 7), "cat>dog": (3, 5), "dog>cat": (5, 3)}


def temiz_etiketler(ws):
    import torch  # yalnız train.pt okumak için
    tr = torch.load(os.path.join(ws, "data/cifar10/train.pt"), weights_only=False)
    return np.asarray(tr["labels"])


def ece(p, y, nbin=15):
    conf = p.max(1); pred = p.argmax(1); acc = (pred == y)
    kenar = np.linspace(0, 1, nbin + 1); e = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def kos_dizini(ws, varyant, kosul, seed):
    c = sorted(glob.glob(os.path.join(ws, f"runs/*_{varyant}-{kosul}_s{seed}")))
    return c[-1] if c else None


SON = ""
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--varyant", default="baseline")
    ap.add_argument("--cleanlab", type=int, default=1)
    a = ap.parse_args()
    global SON, KOSULLAR
    SON = "" if a.varyant == "baseline" else "-" + a.varyant
    import glob as _g
    KOSULLAR = [k for k in KOSULLAR if _g.glob(os.path.join(a.ws, f"runs/*_{a.varyant}-{k}_s0"))]
    ws = os.path.abspath(a.ws)
    y50 = temiz_etiketler(ws)
    sp = json.load(open(os.path.join(ws, "data/splits/split_seed0.json")))
    tr_idx = np.asarray(sp["train_idx"]); va_idx = np.asarray(sp["val_idx"])
    y_tr = y50[tr_idx]; y_va = y50[va_idx]
    satirlar = []  # (kosul, seed, olcu, deger)
    t0 = time.time()

    def ekle(k, s, o, v):
        satirlar.append((k, s, o, float(v)))

    for k in KOSULLAR:
        for s in range(5):
            d = kos_dizini(ws, a.varyant, k, s)
            if d is None:
                print("EKSIK", k, s); continue
            P = np.load(os.path.join(d, "preds.npz"))
            assert np.array_equal(P["train_idx"], tr_idx) and np.array_equal(P["val_idx"], va_idx)
            N = np.load(os.path.join(ws, f"data/noisy/{k}_s{s}.npz"))
            yn = N["train_noisy"]; m = N["train_mask"].astype(bool); vn = N["val_noisy"]
            assert np.array_equal(m, yn != y_tr)
            met = json.load(open(os.path.join(d, "metrics.json")))
            done = json.load(open(os.path.join(d, ".done")))
            egri = json.load(open(os.path.join(d, "egri.json")))

            pv = P["val_tta2"].astype(np.float64); pv /= pv.sum(1, keepdims=True)
            pred_v = pv.argmax(1)
            acc_v = (pred_v == y_va).mean()
            assert abs(acc_v - met["val_acc"]) < 6e-4, (k, s, acc_v, met["val_acc"])
            ekle(k, s, "val_acc_tta2", acc_v)
            ekle(k, s, "val_acc_notta", (P["val_notta"].argmax(1) == y_va).mean())
            ekle(k, s, "val_noisy_acc_tta2", (pred_v == vn).mean())
            ekle(k, s, "ece_val_tta2", ece(pv, y_va))
            pn = P["val_notta"].astype(np.float64); pn /= pn.sum(1, keepdims=True)
            ekle(k, s, "ece_val_notta", ece(pn, y_va))
            ekle(k, s, "ort_guven_val_tta2", pv.max(1).mean())
            # sınıf bazlı
            for c in range(10):
                mc = y_va == c
                ekle(k, s, f"val_acc_{SINIF[c]}", (pred_v[mc] == c).mean())
            for ad, (src, tgt) in CIFTLER.items():
                mc = y_va == src
                ekle(k, s, f"val_kacak_{ad}", (pred_v[mc] == tgt).mean())  # kaynak sınıfın hedefe kaçışı
            src5 = np.isin(y_va, [9, 2, 4, 3, 5])
            ekle(k, s, "val_acc_kaynak5", (pred_v[src5] == y_va[src5]).mean())
            ekle(k, s, "val_acc_diger5", (pred_v[~src5] == y_va[~src5]).mean())

            # ezber (train45k)
            for tag in ["notta", "tta2"]:
                pt = P[f"train_{tag}"].astype(np.float64); pt /= pt.sum(1, keepdims=True)
                pr = pt.argmax(1)
                if m.any():
                    ekle(k, s, f"ezber_pred_eq_noisy_{tag}", (pr[m] == yn[m]).mean())
                    ekle(k, s, f"ezber_pred_eq_true_{tag}", (pr[m] == y_tr[m]).mean())
                    ekle(k, s, f"ezber_pred_other_{tag}", ((pr[m] != yn[m]) & (pr[m] != y_tr[m])).mean())
                ekle(k, s, f"train_clean_subset_acc_{tag}", (pr[~m] == y_tr[~m]).mean())
                if tag == "notta":
                    p_own = pt[np.arange(len(yn)), yn]
                    ekle(k, s, "p_kendi_temiz_ort", p_own[~m].mean())
                    if m.any():
                        ekle(k, s, "p_kendi_gurultulu_ort", p_own[m].mean())
                        ekle(k, s, "auroc_p_kendi_vs_mask", roc_auc_score(m, -p_own))
                        # self-confidence eşiği: p_own < 1/K kaba bayrak
                        # LS=0.2 tavanı: hedef dağılım 0.82 / 0.02 → doygun tahmin p_own≈0.82
                        ekle(k, s, "p_kendi_gurultulu_gt0.5_oran", (p_own[m] > 0.5).mean())
                        ekle(k, s, "p_kendi_temiz_gt0.5_oran", (p_own[~m] > 0.5).mean())
                        # argmax != gözlenen etiket kuralı (en basit filtre)
                        flag = pr != yn
                        tp = (flag & m).sum()
                        ekle(k, s, "argmaxfiltre_precision", tp / max(flag.sum(), 1))
                        ekle(k, s, "argmaxfiltre_recall", tp / m.sum())
                    ekle(k, s, "p_kendi_max_temiz_q99", np.quantile(p_own[~m], 0.99))
                    if a.cleanlab:
                        from cleanlab.filter import find_label_issues
                        iss = find_label_issues(labels=yn, pred_probs=pt.astype(np.float32))
                        ekle(k, s, "cleanlab_insample_n_bayrak", iss.sum())
                        if m.any():
                            tp = (iss & m).sum()
                            ekle(k, s, "cleanlab_insample_precision", tp / max(iss.sum(), 1))
                            ekle(k, s, "cleanlab_insample_recall", tp / m.sum())
                            # temizlenmiş kümede kalan gürültü oranı
                            kalan = ~iss
                            ekle(k, s, "cleanlab_insample_kalan_gurultu", m[kalan].mean())
                        else:
                            ekle(k, s, "cleanlab_insample_precision", 0.0)

            # eğri: erken durdurma başlığı (TTA'sız eğri)
            ev = [e for e in egri if isinstance(e.get("epoch"), int)]
            cv = np.array([e["val_acc_notta"] for e in ev]); nv = np.array([e["val_noisy_acc_notta"] for e in ev])
            ekle(k, s, "egri_temiz_son", cv[-1])
            ekle(k, s, "egri_temiz_max", cv.max())
            ekle(k, s, "egri_temiz_argmax_epoch", cv.argmax())
            ekle(k, s, "erken_durdurma_kehanet_bas", cv.max() - cv[-1])
            j = int(np.flatnonzero(nv == nv.max())[-1])  # eşitlikte en geç epoch
            ekle(k, s, "gurultulu_val_argmax_epoch", j)
            ekle(k, s, "gurultulu_val_secim_temiz", cv[j])
            ekle(k, s, "gurultulu_val_secim_bas", cv[j] - cv[-1])
            ekle(k, s, "egri_monoton_ihlal_sayisi", int((np.diff(cv) < 0).sum()))
            ekle(k, s, "tta_kazanci", acc_v - cv[-1])

            # maliyet
            ekle(k, s, "egitim_sure_sn", met["egitim_sure_sn"])
            ekle(k, s, "derleme_isinma_sn", met["derleme_isinma_sn"])
            ekle(k, s, "derleme_tahmini_sn", met["derleme_tahmini_sn"])
            ekle(k, s, "kosum_duvar_sn_done", done["sure_sn"])
            ekle(k, s, "tepe_bellek_gb", met["tepe_bellek_gb"])

    import pandas as pd
    df = pd.DataFrame(satirlar, columns=["kosul", "seed", "olcu", "deger"])
    out = os.path.join(ws, f"sonuclar/hata-kirilim{SON}.csv")
    df.to_csv(out, index=False, float_format="%.6g")

    # koşul özetleri
    oz = {}
    piv = df.pivot_table(index=["kosul", "olcu"], columns="seed", values="deger")
    for (k, o), row in piv.iterrows():
        v = row.dropna().values
        oz.setdefault(k, {})[o] = {"ort": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                                   "min": float(v.min()), "max": float(v.max()), "n": int(len(v)),
                                   "seedler": [float(x) for x in v]}

    # boşluk ve MDE
    base = np.array(oz["sym0"]["val_acc_tta2"]["seedler"])
    ek = {}
    from scipy.stats import nct, t as tdist
    def mde(sd_diff, n=5, alpha=0.05, guc=0.8):
        df_ = n - 1; tc = tdist.ppf(1 - alpha / 2, df_)
        lo, hi = 0.0, 10 * sd_diff
        for _ in range(60):
            mid = (lo + hi) / 2; ncp = mid / (sd_diff / np.sqrt(n))
            g = 1 - nct.cdf(tc, df_, ncp) + nct.cdf(-tc, df_, ncp)
            g = 1.0 if not np.isfinite(g) else g  # scipy nct büyük ncp'de nan verir
            lo, hi = (lo, mid) if g >= guc else (mid, hi)
        return hi
    for k in KOSULLAR:
        v = np.array(oz[k]["val_acc_tta2"]["seedler"])
        sd = v.std(ddof=1)
        ek[k] = {"bosluk_vs_sym0": float(base.mean() - v.mean()),
                 "sd": float(sd),
                 "mde_rho0": float(mde(np.sqrt(2) * sd)),
                 "mde_rho05": float(mde(sd)),
                 "t_kritik_tek_ornek_esik_rho0": float(tdist.ppf(0.975, 4) * np.sqrt(2) * sd / np.sqrt(5))}
    # asym40 seed varyansı kaynağı: toplam val_acc'yi sınıf katkılarına ayır (her sınıf 500/5000 = 0.1 ağırlık)
    a40 = {}
    tot = np.array(oz["asym40"]["val_acc_tta2"]["seedler"])
    for c in SINIF:
        v = np.array(oz["asym40"][f"val_acc_{c}"]["seedler"]) * 0.1
        a40[c] = {"katki_var": float(np.cov(v, tot)[0, 1] / tot.var(ddof=1)), "sd_x0.1": float(v.std(ddof=1))}
    rapor = {"kosul_ozet": oz, "bosluk_mde": ek, "asym40_varyans_ayrisimi": a40, "sure_sn": time.time() - t0}
    json.dump(rapor, open(os.path.join(ws, f"sonuclar/hata-analizi-ozet{SON}.json"), "w"), indent=1, ensure_ascii=False)
    print("yazildi", out, "sure", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
