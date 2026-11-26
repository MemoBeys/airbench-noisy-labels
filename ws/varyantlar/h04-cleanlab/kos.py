#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H04 — cleanlab K=4 out-of-sample temizleme + yeniden eğitim (hipotezler/H04.md). Ebeveyn: baseline-<kosul> (aynı seed).
Tek fark: son eğitim kümesi train45k'nın tamamı değil, cleanlab.filter.find_label_issues(labels=train_noisy, pred_probs=P_oos)
tarafından İŞARETLENMEYEN örneklerdir (gürültülü etiketleriyle). Epoch-bazlı reçete korunur (rakibin ceil(8·len(loader))).

TEK SÜREÇ, derleme paylaşımlı (kart uygulama notu). main_kancasi içinde gerçek koşum (run != "warmup"):
  1. Katlar: StratifiedKFold(4, shuffle=True, random_state=seed) yalnız train_noisy'ye göre; atamalar <run>/katlar.npz (+sha256).
  2. k=0..3: RNG'ler 10000+10·seed+k ile bağlanır; köprünün CifarLoader'ı sarılır, train yükleyicisi kat-eğitim alt kümesine
     indirgenir (proc_images boş, epoch 0 iken); orig_main(f"kat{k}", model) (rakibin model.reset()'i ağırlıkları sıfırlar);
     tutulan katta köprünün train_tta2 üretimiyle AYNI fonksiyon (rakibin infer(model, loader, 2)) → float32 softmax.
     Kat koşumlarında köprünün print_training_details/evaluate'i DEVRE DIŞI: kayıtlar <run>/katlar/k<k>.json'a gider, val
     değerlendirmesi hiç yapılmaz (evaluate NaN döndürür; kat val çıktısı hiçbir karar için yoktur). Kat içi NaN denetimi
     (her epoch son batch kaybı) ve şans-düzeyi denetimi (tutulan katta gürültülü-etiket doğruluğu ≥ 0.2) → ihlalde istisna.
  3. P_oos (45000×10, float32, satır-normalize) → find_label_issues (kart ayarları; imza varsayılanları assert ile denetlenir).
  4. RNG'ler seed ile yeniden bağlanır; train yükleyicisi ~bayrak alt kümesine indirgenir; orig_main(run, model) = son eğitim
     (köprünün kayıt/progress/egri/preds yolu aynen; preds train_tta2/train_notta tam 45k).
Erişim: yöntem yolu yalnız train_noisy (KS.egitim_etiketleri / köprü yükleyicisi) ve kendi kat tahminleri. Temiz etiket/maske
yalnız son_islem (değerlendirici) içinde.

  python varyantlar/h04-cleanlab/kos.py --kosul sym40 --seed 0 --run-dir {RUN_DIR}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import kopru_sarmal as KS  # noqa: E402

import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

K_KAT = 4
SANS_ALT = 0.2  # köprü kuralı alt_sinir val_noisy_acc 0.2 ile eşdeğer (kat: tutulan katta gürültülü-etiket doğruluğu)
CL_KART = {  # kart "find_label_issues ayarları (ön-tanımlı)"; n_jobs ayrıca 1'e sabitlenir
    "filter_by": "prune_by_noise_rate", "frac_noise": 1.0, "num_to_remove_per_class": None,
    "min_examples_per_class": 1, "confident_joint": None, "multi_label": False, "return_indices_ranked_by": None,
}
CL_KART_IMZADA_OLMAYAN = {"low_memory": False}  # kart listesinde; cleanlab 2.9.0 imzasında yok (kayıt amaçlı)


def kat_atamasi(train_noisy, seed):
    from sklearn.model_selection import StratifiedKFold
    kat = np.full(len(train_noisy), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=K_KAT, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(train_noisy)), train_noisy)):
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(train_noisy)  # (ii)
        assert (kat[te] == -1).all()
        kat[te] = k
    assert (kat >= 0).all()
    return kat


def seed_bagla(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def indirge(L, idx_gpu):
    """Köprü train yükleyicisini (train45k, train_noisy) bir alt kümeye indirger. İlk __iter__'den önce çağrılmalı."""
    import torch
    assert L.epoch == 0 and not L.proc_images, "yükleyici zaten iterasyona girmiş"
    L.images = L.images[idx_gpu].contiguous(memory_format=torch.channels_last)
    L.labels = L.labels[idx_gpu].clone()
    return L


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kosul"); ap.add_argument("--seed", type=int)
    on, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    train_noisy = KS.egitim_etiketleri(on.kosul, on.seed)
    assert len(train_noisy) == 45000
    kat = kat_atamasi(train_noisy, on.seed)
    D = {"kat_kayit": [], "kat_sure_sn": [], "kat_duvar_sn": [], "kat_oos_noisy_acc": [], "ilk_logit": [],
         "reset_parmak": [], "kat_son_parmak": [], "final_indirgendi": 0, "yakala": False, "model": None,
         "P_oos": None, "bayrak": None, "cl": {}, "rd": None}

    # ---------- rakip kancası: F vekili (yalnız ilk-batch logit/parmak izi yakalar; kayıp aynen geçer) ----------
    import torch.nn.functional as _F
    _orig_ce = _F.cross_entropy

    def cross_entropy(input, target, *args, **kw):
        if D["yakala"]:
            D["yakala"] = False
            D["ilk_logit"].append(input.detach()[:16].float().cpu().clone())
            D["reset_parmak"].append(D["model"].head.weight.detach().float().abs().sum().item())
        return _orig_ce(input, target, *args, **kw)

    def rakip_kancasi(G):
        D["rakip_ptd"] = G["print_training_details"]  # rakibin ORİJİNAL yazdırıcısı (köprü sarmadan önce)
        G["F"] = KS.F_vekili("F_vekil_h04_gozlem", cross_entropy)

    def main_kancasi(orig_main, G):
        import torch

        def main(run, model):
            if run == "warmup":
                return orig_main(run, model)
            D["model"] = model
            kopru_yukleyici, kopru_ptd, kopru_eval = G["CifarLoader"], G["print_training_details"], G["evaluate"]
            NOISY = torch.from_numpy(train_noisy).cuda()
            P_oos = np.zeros((45000, 10), dtype=np.float32)
            dolu = np.zeros(45000, dtype=bool)
            try:
                for k in range(K_KAT):
                    t_kat = time.time()
                    tr_idx, te_idx = np.flatnonzero(kat != k), np.flatnonzero(kat == k)
                    TR, TE = torch.from_numpy(tr_idx).cuda(), torch.from_numpy(te_idx).cuda()
                    kayit = []

                    def CL_kat(path, train=True, batch_size=500, aug=None):
                        L = kopru_yukleyici(path, train=train, batch_size=batch_size, aug=aug)
                        if train:
                            assert len(L.labels) == 45000 and torch.equal(L.labels, NOISY), "köprü train_noisy vermedi"
                            indirge(L, TR)
                        return L

                    def ptd_kat(variables, is_final_entry):
                        r = {c: variables.get(c) for c in ("epoch", "step", "train_acc", "time_seconds")}
                        if not is_final_entry and variables.get("outputs") is not None:
                            with torch.no_grad():
                                r["loss"] = _orig_ce(variables["outputs"].float(), variables["labels"],
                                                     label_smoothing=0.2).item()
                            if not math.isfinite(r["loss"]):
                                raise RuntimeError(f"kat{k} epoch {r['epoch']}: kayıp NaN/Inf — DUR")
                        kayit.append(r)
                        pr = {"faz": f"kat{k}", "adim": r["step"], "epoch": r["epoch"]}
                        if "loss" in r:
                            pr["loss"] = r["loss"]
                        KS.atomik_json(Path(D["rd"]) / "progress.json", pr)
                        return D["rakip_ptd"](variables, is_final_entry)

                    def evaluate_kat(model_, loader, tta_level=0):
                        return float("nan")  # kat koşumlarında val değerlendirmesi yapılmaz (karar girdisi değil)

                    G["CifarLoader"], G["print_training_details"], G["evaluate"] = CL_kat, ptd_kat, evaluate_kat
                    seed_bagla(10000 + 10 * on.seed + k)
                    D["yakala"] = True
                    orig_main(f"kat{k}", model)
                    torch.cuda.synchronize()
                    assert not D["yakala"] and len(D["ilk_logit"]) == k + 1, "kat eğitimi kayıp çağırmadı"
                    D["kat_son_parmak"].append(model.head.weight.detach().float().abs().sum().item())
                    # tutulan kat: köprünün train_tta2 üretimiyle aynı fonksiyon (rakip infer, tta 2)
                    Lh = kopru_yukleyici("cifar10", train=True, batch_size=2000, aug=None)
                    assert torch.equal(Lh.labels, NOISY)
                    indirge(Lh, TE)
                    logit = G["infer"](model, Lh, 2)
                    p = torch.softmax(logit.float(), 1).cpu().numpy().astype(np.float32)
                    del Lh, logit
                    torch.cuda.empty_cache()
                    assert p.shape == (len(te_idx), 10) and np.isfinite(p).all(), "P_oos sonlu değil"
                    P_oos[te_idx] = p
                    assert not dolu[te_idx].any()
                    dolu[te_idx] = True
                    acc_k = float((p.argmax(1) == train_noisy[te_idx]).mean())
                    D["kat_oos_noisy_acc"].append(acc_k)
                    if acc_k < SANS_ALT:
                        raise RuntimeError(f"kat{k}: tutulan katta gürültülü-etiket doğruluğu {acc_k:.3f} < {SANS_ALT} (şans düzeyi) — DUR")
                    son = [r for r in kayit if r["epoch"] == "eval"]
                    D["kat_sure_sn"].append(float(son[-1]["time_seconds"]) if son else float("nan"))
                    D["kat_duvar_sn"].append(round(time.time() - t_kat, 2))
                    D["kat_kayit"].append(kayit)
                    (Path(D["rd"]) / "katlar").mkdir(exist_ok=True)
                    KS.atomik_json(Path(D["rd"]) / "katlar" / f"k{k}.json",
                                   {"kat": k, "rng_seed": 10000 + 10 * on.seed + k, "n_egitim": int(len(tr_idx)),
                                    "n_tutulan": int(len(te_idx)), "adim": int(kayit[-2]["step"]) if len(kayit) >= 2 else None,
                                    "tutulan_noisy_acc_tta2": acc_k, "egitim_sure_sn": D["kat_sure_sn"][-1],
                                    "duvar_sn": D["kat_duvar_sn"][-1], "epochs": kayit})
                    print(f"[h04] kat{k}: n_egitim={len(tr_idx)} adim={kayit[-2]['step']} tutulan_noisy_acc={acc_k:.4f} "
                          f"duvar={D['kat_duvar_sn'][-1]}s", flush=True)
            finally:
                G["CifarLoader"], G["print_training_details"], G["evaluate"] = kopru_yukleyici, kopru_ptd, kopru_eval
            assert dolu.all()
            P_oos /= P_oos.sum(1, keepdims=True)

            # ---- cleanlab (CPU) ----
            t_cl = time.time()
            import cleanlab
            from cleanlab.count import compute_confident_joint
            from cleanlab.filter import find_label_issues
            sig = inspect.signature(find_label_issues)
            vars_ = {n: (None if p.default is inspect.Parameter.empty else p.default) for n, p in sig.parameters.items()}
            for n, v in CL_KART.items():
                assert n in vars_ and vars_[n] == v, f"cleanlab varsayılanı karttan farklı: {n}={vars_.get(n)!r} (kart {v!r})"
            bayrak = find_label_issues(labels=train_noisy, pred_probs=P_oos, n_jobs=1, **CL_KART)
            assert bayrak.dtype == bool and bayrak.shape == (45000,)
            cj = compute_confident_joint(train_noisy, P_oos)  # kayıt (yöntem tarafı)
            D["cl"] = {"cleanlab_surum": cleanlab.__version__,
                       "imza_varsayilanlari": {n: repr(v) for n, v in vars_.items() if n not in ("labels", "pred_probs")},
                       "kart_ayarlari": {n: repr(v) for n, v in CL_KART.items()}, "n_jobs": 1,
                       "kart_listesinde_imzada_olmayan": {n: repr(v) for n, v in CL_KART_IMZADA_OLMAYAN.items()},
                       "confident_joint": cj.tolist(),
                       "bayrak_sinif_basina_gurultulu_etikete_gore": np.bincount(train_noisy[bayrak], minlength=10).tolist(),
                       "cleanlab_sn": round(time.time() - t_cl, 2)}
            D["P_oos"], D["bayrak"] = P_oos, bayrak
            keep = np.flatnonzero(~bayrak)
            D["n_kalan"] = int(len(keep))
            KEEP = torch.from_numpy(keep).cuda()
            print(f"[h04] cleanlab: bayrak={int(bayrak.sum())} ({bayrak.mean():.4f}) n_kalan={len(keep)} "
                  f"sure={D['cl']['cleanlab_sn']}s", flush=True)

            def CL_son(path, train=True, batch_size=500, aug=None):
                L = kopru_yukleyici(path, train=train, batch_size=batch_size, aug=aug)
                if train:
                    assert len(L.labels) == 45000 and torch.equal(L.labels, NOISY), "köprü train_noisy vermedi"
                    indirge(L, KEEP)
                    D["final_indirgendi"] += 1
                return L
            G["CifarLoader"] = CL_son
            seed_bagla(on.seed)
            D["yakala"] = True
            try:
                return orig_main(run, model)  # SON EĞİTİM: köprünün kayıt yolu (durum/progress/egri) yalnız burada
            finally:
                G["CifarLoader"] = kopru_yukleyici
        return main

    def son_islem(rd, kosul, seed, y_tr, **_):
        # ===== DEĞERLENDİRİCİ (eğitim bitti): temiz etiket yalnız burada =====
        import hashlib
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        bayrak, P_oos = D["bayrak"], D["P_oos"]
        n_kalan = D["n_kalan"]
        beklenen_adim = 8 * (n_kalan // 2000)
        assert int(m["adim_sayisi"]) == beklenen_adim, (m["adim_sayisi"], beklenen_adim)
        # preds.npz: tam 45k + yöntem yolundaki P_oos ayrı anahtarla
        with np.load(rd / "preds.npz") as z:
            P = {k: z[k] for k in z.files}
        assert len(P["train_tta2"]) == 45000 and len(P["train_notta"]) == 45000
        P["train_oos_tta2"] = P_oos.astype(np.float32)
        tmp = rd / "preds.tmp.npz"
        np.savez_compressed(tmp, **P)
        tmp.replace(rd / "preds.npz")
        np.savez_compressed(rd / "katlar.npz", kat=kat, bayrak=bayrak)
        kat_sha = hashlib.sha256(np.ascontiguousarray(kat).tobytes()).hexdigest()
        gurultu = train_noisy != y_tr
        tp = int((bayrak & gurultu).sum())
        # (iii) reset: her katın ilk-batch logitleri bir öncekinden farklı; reset sonrası parmak izi önceki katın sonundan farklı
        L = D["ilk_logit"]
        logit_farkli = all(not np.array_equal(L[i].numpy(), L[i - 1].numpy()) for i in range(1, len(L)))
        parmak_farkli = all(abs(D["reset_parmak"][i] - D["kat_son_parmak"][i - 1]) > 1e-3 for i in range(1, len(D["reset_parmak"])))
        reset_ok = int(len(L) == K_KAT + 1 and logit_farkli and parmak_farkli)
        mm = {"cl_bayrak_sayisi": int(bayrak.sum()), "cl_bayrak_orani": float(bayrak.mean()), "n_kalan": n_kalan,
              "beklenen_adim_sayisi": beklenen_adim,
              "cl_precision": float(tp / bayrak.sum()) if bayrak.any() and gurultu.any() else None,
              "cl_recall": float(tp / gurultu.sum()) if gurultu.any() else None,
              "kalan_gercek_gurultu_orani": float(gurultu[~bayrak].mean()),
              "atilan_gercek_gurultu_orani": float(gurultu[bayrak].mean()) if bayrak.any() else None,
              "atilan_gercek_gurultulu_sayisi": tp, "atilan_dogru_etiketli_sayisi": int((bayrak & ~gurultu).sum()),
              "kat_oos_noisy_acc_ort": float(np.mean(D["kat_oos_noisy_acc"])),
              "kat_egitim_sure_sn_toplam": round(float(np.sum(D["kat_sure_sn"])), 3),
              "toplam_algoritmik_egitim_sn": round(float(np.sum(D["kat_sure_sn"])) + float(m["egitim_sure_sn"]), 3),
              "kat_duvar_sn_toplam": round(float(np.sum(D["kat_duvar_sn"])), 2),
              "cleanlab_sn": D["cl"]["cleanlab_sn"], "kat_reset_ok": reset_ok,
              "degisiklik_devrede": int(n_kalan < 45000 and D["final_indirgendi"] == 1)}
        mm = {k: v for k, v in mm.items() if v is not None}
        # sym0 (ve genel): atılan doğru-etiketli örneklerin (gerçek → OOS argmax) çiftleri — kayıt
        dogru_atilan = np.flatnonzero(bayrak & ~gurultu)
        ciftler = {}
        for i in dogru_atilan:
            key = f"{int(y_tr[i])}->{int(P_oos[i].argmax())}"
            ciftler[key] = ciftler.get(key, 0) + 1
        b = {"degisiklik": "son eğitim kümesi train45k → ~find_label_issues(train_noisy, P_oos K=4 OOS TTA2) (epoch-bazlı)",
             "kat_bolme": f"StratifiedKFold(n_splits=4, shuffle=True, random_state={seed}) train_noisy'ye göre",
             "kat_atamasi_sha256": kat_sha, "kat_dosyasi": "katlar.npz (kat int8, bayrak bool)",
             "kat_rng_seedleri": [10000 + 10 * seed + k for k in range(K_KAT)], "son_egitim_rng_seed": seed,
             "kat_oos_noisy_acc": D["kat_oos_noisy_acc"], "kat_egitim_sure_sn": D["kat_sure_sn"],
             "kat_duvar_sn": D["kat_duvar_sn"], "kat_ilk_batch_logit_farkli": bool(logit_farkli),
             "reset_parmak_izi": D["reset_parmak"], "kat_son_parmak_izi": D["kat_son_parmak"],
             "cleanlab": D["cl"], "atilan_dogru_etiketli_ciftler_gercek_to_oosargmax":
                 dict(sorted(ciftler.items(), key=lambda x: -x[1])[:15]),
             "kayit_yalitimi": "kat koşumlarında köprü ptd/evaluate devre dışı; kat kayıtları katlar/k<k>.json; "
                               "metrics/egri/progress(son) yalnız son eğitimden",
             "not_ezber_metrikleri": "train_fit_* köprü tanımıyla tam 45k (atılanlar dahil) üzerinden"}
        return mm, b

    # run-dir'i kancalardan önce öğren (progress/katlar yazımı için)
    import argparse as _ap
    p2 = _ap.ArgumentParser(add_help=False); p2.add_argument("--run-dir", default=None)
    rd_on, _ = p2.parse_known_args(argv if argv is not None else sys.argv[1:])
    import os
    D["rd"] = str(Path(rd_on.run_dir or os.environ.get("RUN_DIR", ".")).resolve())
    return KS.kos(argv if argv is not None else sys.argv[1:], "h04-cleanlab",
                  rakip_kancasi=rakip_kancasi, main_kancasi=main_kancasi, son_islem=son_islem)


if __name__ == "__main__":
    sys.exit(main())
