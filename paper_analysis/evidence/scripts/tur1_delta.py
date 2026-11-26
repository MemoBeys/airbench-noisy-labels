#!/usr/bin/env python3
"""Faz 5 tur 1 kanıt deltası — build_evidence.py §4d'den `uret(globals())` ile çağrılır (tek başına koşmaz).

Hakem maddeleri (notes/review.md) → kayıt grupları (yalnız CPU; GPU koşumu yok; test etiketi kullanılmaz):
  4.1      OGR-*   örneklem-içi (H02 öğretmeni = baseline preds train_tta2) vs OOS (H04 K=4 kat tahmini train_oos_tta2)
                   argmax yeniden etiketlemenin kalan gerçek gürültüsü ρ, değişen oran, bozulan/düzelen etiket sayısı.
                   YALNIZ ÖLÇÜM: OOS-argmax ile yeniden etiketlenmiş kümeyle EĞİTİM koşulmadı.
  1.2/tart ORT-*   H02 değişen kümesi ∩ H04 bayrakları (katlar.npz['bayrak']): |∩|/|bayrak|, |∩|/|değişen|, Jaccard.
  5.3/9.x  GVAL-*, C-VALN-*, A-VAL-*-val_noisy_acc
                   gürültülü-val5k (yöntemlere açık tek val) ile sıralama/seçim ve kart kararlarının yeniden verilmesi.
  4.2      ESIT-*  eşit (2×) hesap: E01 16 epoch vs H02 vs baseline 8 epoch (sym0/sym40/asym40, val-only);
                   + A-E01-ep*-*-val_acc_notta{,_en_iyi_epoch_deger} (kehanet tepe değerleri).
  0.1      H01K-*  H01 koşul-bağımlı etki (Holm-5, iki test) + ezber farkı; CH-* F1 için tekleştirilmiş Holm anlamlılığı.
Temiz etiket yalnız değerlendirici olarak (data/cifar10/train.pt + split_seed0 train_idx) okunur; hizalama H02/H04 koşumlarının
kendi metrics.json değerleriyle assert edilir.
"""
import glob
import hashlib
import json
import os

import numpy as np
from scipy import stats

OGR_NOT = ("Yalnız ölçüm: OOS öğretmenin argmax'ıyla yeniden etiketlenmiş kümeyle EĞİTİM koşulmadı. ρ_OOS, H04 koşumlarının "
           "yöntem yolunda kaydettiği K=4 kat tahmininden (preds.npz['train_oos_tta2'], TTA2) hesaplandı; kat öğretmeni "
           "33 750 örnekle 128 adım eğitilir (H02 öğretmeni = baseline, 45 000 örnek, 176 adım). Temiz etiket yalnız "
           "değerlendiricide okundu.")
OGR_UYARI = ("Beklenti notu (beklenti-ihlali.md, ölçüt/mekanizma denetimi): hakem ve CL literatürü OOS olasılıkları tercih eder; "
             "argmax yeniden etiketlemede ölçülen yön terstir (ρ_OOS > ρ_in, 5/5 koşul). Mekanizma bağlı: (a) ρ_in ve H04 "
             "bayrak/kalan gürültü koşumların kendi metrics.json'ıyla birebir, H02 ebeveyn preds sha256 eşleşiyor; (b) kat "
             "öğretmeninin tutulan katta gürültülü-etiket uyumu (katlar/k*.json tutulan_noisy_acc_tta2) ρ_OOS ile tutarlı; "
             "(c) fark iki kaynaklı: OOS doğru etiketleri ~3× daha çok bozar (bozulan_dogru), gürültülüleri ancak biraz daha "
             "çok düzeltir; kat öğretmeni %75 veri/128 adımdır (D14 ayrıştırması). OOS-argmax ile EĞİTİM koşulmadı.")
GVAL_NOT = ("Gürültülü-val5k (val_noisy_acc, TTA2) yöntemlerin görebildiği tek doğrulama kümesidir; makaledeki seçimler temiz "
            "val5k ile yapıldı. Bu kayıtlar 'seçim gürültülü-val ile yapılsaydı' karşı-olgusunu mevcut koşumlardan hesaplar; "
            "yeni koşum yok. sym0'da gürültülü-val = temiz-val (assert).")


def uret(g):
    ekle, R, acc, kiyas, holm, arr = g["ekle"], g["R"], g["acc"], g["kiyas"], g["holm"], g["arr"]
    KOS, GOK, SEED, WS, rel, VERI = g["KOS"], g["GOK"], g["SEED"], g["WS"], g["rel"], g["VERI"]
    e01, welch_ss, boot_cells, E01_NOT, capraz = g["e01"], g["welch_ss"], g["boot_cells"], g["E01_NOT"], g["capraz"]
    runs = g["runs"]

    # ------------------------------------------------------------ temiz etiket (değerlendirici)
    import torch
    t50 = np.asarray(torch.load(f"{WS}/data/cifar10/train.pt", map_location="cpu", weights_only=False)["labels"]).astype(np.int64)
    tr = np.asarray(json.load(open(f"{WS}/data/splits/split_seed0.json"))["train_idx"])
    y = t50[tr]

    def ozet(rid, dd, birim, olcek, **ek):
        v = arr(dd) * olcek
        ekle(id=rid, tur="ozet", n=len(v), seed_ozeti=f"s{','.join(map(str, sorted(dd)))} (n={len(v)})",
             deger=round(float(v.mean()), 4), ort=round(float(v.mean()), 4), std=round(float(v.std(ddof=1)), 4),
             seed_degerleri=[round(float(x), 4) for x in v], **g["_tam_alanlar"](v), birim=birim, **ek)

    def kiyas_kaydi(rid, a, b, ek_holm=None, **ek):
        """a = referans, b = yöntem (dict seed→değer, kesir); Δ puan; eşleştirilmiş + Welch."""
        r = kiyas(a, b)
        d = dict(id=rid, tur="kiyas", n=r["n"], deger=round(r["d"], 3), deger_tam=float(r["d"]), birim="puan", delta_std=round(r["d_std"], 3),
                 ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)], p_es=r["pe"], p_W=r["pw"], ust_seed=r["ust"],
                 anlamli=bool(r["pe"] < .05 and r["pw"] < .05))
        if ek_holm:
            d.update(ek_holm)
        d.update(ek)
        ekle(**d)
        return r

    # ================================================================ 1. öğretmen kalitesi: örneklem-içi vs OOS (4.1)
    per = {}
    for k in KOS:
        for s in SEED:
            z = np.load(f"{WS}/data/noisy/{k}_s{s}.npz")
            yn = z["train_noisy"].astype(np.int64)
            assert ((yn != y) == z["train_mask"]).all(), (k, s)
            rb, r2, r4 = R("val", "baseline", k, s), R("val", "H02", k, s), R("val", "H04", k, s)
            pb = rb["dir"] + "/preds.npz"
            # H02'nin gerçekten bu ebeveyn dosyasını okuduğu (kosum_bilgi sha256)
            kb2 = json.load(open(r2["dir"] + "/kosum_bilgi.json"))
            assert kb2["ebeveyn_run_id_relabel"] == rb["run_id"], (k, s)
            assert kb2["ebeveyn_preds_sha256"] == hashlib.sha256(open(pb, "rb").read()).hexdigest(), (k, s)
            with np.load(pb) as P:
                assert (P["train_idx"] == tr).all()
                rin = P["train_tta2"].argmax(1)
            with np.load(r4["dir"] + "/preds.npz") as P:
                assert (P["train_idx"] == tr).all()
                Poos = P["train_oos_tta2"]
                assert Poos.shape == (45000, 10) and np.isfinite(Poos).all()
                roos = Poos.argmax(1)
            bay = np.load(r4["dir"] + "/katlar.npz")["bayrak"]
            katj = [json.load(open(p)) for p in sorted(glob.glob(r4["dir"] + "/katlar/k*.json"))]
            assert len(katj) == 4 and all(j["n_egitim"] == 33750 and j["adim"] == 128 for j in katj), (k, s)
            # çapraz doğrulama: koşumların kendi değerlendirici çıktısı
            assert abs((rin != y).mean() - r2["m"]["relabel_gercek_gurultu_orani"]) < 1e-12, (k, s)
            assert abs((rin != yn).mean() - r2["m"]["relabel_degisen_oran"]) < 1e-12, (k, s)
            assert int(bay.sum()) == r4["m"]["cl_bayrak_sayisi"]
            assert abs((yn != y)[~bay].mean() - r4["m"]["kalan_gercek_gurultu_orani"]) < 1e-12
            gur = yn != y
            ch = rin != yn
            per[(k, s)] = dict(
                rho_in=float((rin != y).mean()), rho_oos=float((roos != y).mean()),
                degisen_in=float(ch.mean()), degisen_oos=float((roos != yn).mean()),
                bozulan_dogru_in=int((~gur & (rin != y)).sum()), bozulan_dogru_oos=int((~gur & (roos != y)).sum()),
                duzelen_gurultulu_in=int((gur & (rin == y)).sum()), duzelen_gurultulu_oos=int((gur & (roos == y)).sum()),
                kesisim_n=int((ch & bay).sum()), bayrak_n=int(bay.sum()), degisen_n=int(ch.sum()),
                kesisim_bayrak_payi=float((ch & bay).sum() / bay.sum()),
                kesisim_degisen_payi=float((ch & bay).sum() / max(ch.sum(), 1)),
                jaccard=float((ch & bay).sum() / max((ch | bay).sum(), 1)),
                src_in=rel(pb), src_oos=rel(r4["dir"]) + "/preds.npz", src_bay=rel(r4["dir"]) + "/katlar.npz",
                run_in=rb["run_id"], run_oos=r4["run_id"])
    capraz.append("tur1 §4d: ρ_in ve değişen oran 25/25 koşumda H02 metrics.json ile, H04 bayrak sayısı/kalan gürültü "
                  "25/25 koşumda H04 metrics.json ile birebir; H02 ebeveyn preds sha256 25/25 eşleşti")

    OGR_MET = [  # (anahtar, birim, açıklama, kaynak tarafı)
        ("rho_in", "kesir", "örneklem-içi argmax yeniden etiketinin gerçek etiketten farklı oranı (= H02 eğitim kümesi kalan gürültüsü)", "in"),
        ("rho_oos", "kesir", "OOS K=4 argmax yeniden etiketinin gerçek etiketten farklı oranı", "oos"),
        ("degisen_in", "kesir", "örneklem-içi argmax ≠ gürültülü etiket oranı", "in"),
        ("degisen_oos", "kesir", "OOS argmax ≠ gürültülü etiket oranı", "oos"),
        ("bozulan_dogru_in", "adet", "doğru etiketi yanlışa çevrilen örnek sayısı (örneklem-içi)", "in"),
        ("bozulan_dogru_oos", "adet", "doğru etiketi yanlışa çevrilen örnek sayısı (OOS)", "oos"),
        ("duzelen_gurultulu_in", "adet", "gürültülü etiketi gerçek etikete düzelen örnek sayısı (örneklem-içi)", "in"),
        ("duzelen_gurultulu_oos", "adet", "gürültülü etiketi gerçek etikete düzelen örnek sayısı (OOS)", "oos"),
    ]
    for k in KOS:
        for an, br, ack, taraf in OGR_MET:
            for s in SEED:
                p = per[(k, s)]
                ekle(id=f"R-OGR-{k}-s{s}-{an}", tur="kosum", metrik=f"ogretmen_{an}", yontem="argmax yeniden etiket ("
                     + ("örneklem-içi, baseline öğretmen" if taraf == "in" else "OOS K=4, H04 kat öğretmenleri") + ")",
                     veri_seti=VERI["train"], kume="train", kosul=k, seed=s, seed_ozeti=f"s{s}", deger=p[an], birim=br,
                     kaynak_dosya=p["src_" + taraf], run_id=p["run_" + taraf],
                     kaynak_satir=("anahtar train_tta2" if taraf == "in" else "anahtar train_oos_tta2") +
                     " → argmax; karşı: data/noisy/<k>_s<s>.npz train_noisy + data/cifar10/train.pt[split train_idx]",
                     aciklama=ack, hipotez="review-4.1", **{"not": OGR_NOT})
            dd = {s: per[(k, s)][an] for s in SEED}
            ozet(f"A-OGR-{k}-{an}", dd, "%" if br == "kesir" else "adet", 100 if br == "kesir" else 1,
                 metrik=f"ogretmen_{an}", yontem="argmax yeniden etiket (" + ("örneklem-içi" if taraf == "in" else "OOS K=4") + ")",
                 veri_seti=VERI["train"], kume="train", kosul=k, kaynak_dosya="WS/runs/*/preds.npz (bkz. turetim)",
                 kaynak_satir=f"kayıtlar R-OGR-{k}-s*-{an}", turetim="ortalama ± std(ddof=1), 5 seed", aciklama=ack,
                 hipotez="review-4.1", **{"not": OGR_NOT})
        for an in ("rho", "degisen", "bozulan_dogru"):
            br = "kesir" if an in ("rho", "degisen") else "adet"
            a = {s: per[(k, s)][f"{an}_in"] for s in SEED}
            b = {s: per[(k, s)][f"{an}_oos"] for s in SEED}
            if br == "adet":
                r = kiyas(a, b)  # kiyas puan için ×100 yapar → adet için geri böl
                ekle(id=f"C-OGR-{an}-oosvin-{k}", tur="kiyas", metrik=f"delta_ogretmen_{an}", yontem="OOS K=4 argmax",
                     referans="örneklem-içi argmax (H02)", veri_seti=VERI["train"], kume="train", kosul=k, n=r["n"],
                     seed_ozeti="s0-4 (seed indeksiyle eşli; farklı eğitim koşumları)", deger=round(r["d"] / 100, 1),
                     birim="adet", delta_std=round(r["d_std"] / 100, 1), p_es=r["pe"], p_W=r["pw"],
                     anlamli=bool(r["pe"] < .05 and r["pw"] < .05), ust_seed=r["ust"],
                     kaynak_dosya="WS/runs/*/preds.npz", kaynak_satir=f"A-OGR-{k}-{an}_in, A-OGR-{k}-{an}_oos",
                     turetim="Δ = OOS − örneklem-içi; eşleştirilmiş + Welch t", hipotez="review-4.1", **{"not": OGR_NOT})
            else:
                kiyas_kaydi(f"C-OGR-{an}-oosvin-{k}", a, b, metrik=f"delta_ogretmen_{an}", yontem="OOS K=4 argmax",
                            referans="örneklem-içi argmax (H02)", veri_seti=VERI["train"], kume="train", kosul=k,
                            seed_ozeti="s0-4 (seed indeksiyle eşli; farklı eğitim koşumları)",
                            kaynak_dosya="WS/runs/*/preds.npz", kaynak_satir=f"A-OGR-{k}-{an}_in, A-OGR-{k}-{an}_oos",
                            turetim="Δ = OOS − örneklem-içi [puan]; eşleştirilmiş + Welch t", hipotez="review-4.1",
                            **({"uyari": OGR_UYARI} if an == "rho" else {}), **{"not": OGR_NOT})
    # kat öğretmeni bütçesi (OOS dezavantajının kaynağı) — kayıt
    r4 = R("val", "H04", "sym40", 0)
    ekle(id="OGR-kat-ogretmen-butcesi", tur="kosum", metrik="kat_ogretmen_n_egitim_adim", yontem="H04 K=4 kat öğretmeni",
         veri_seti=VERI["train"], kume="train", kosul="tüm koşullar", seed_ozeti="25 koşum × 4 kat (assert)",
         deger=128, birim="adım", n_egitim=33750, kaynak_dosya=rel(r4["dir"]) + "/katlar/k0.json",
         kaynak_satir="anahtarlar n_egitim, adim (100/100 katta aynı; assert)", hipotez="review-4.1",
         aciklama="Tam (H02) öğretmen: 45 000 örnek, 176 adım (R-VAL-baseline-*-adim_sayisi).")

    # ================================================================ 2. H02 ∩ H04 işaret örtüşmesi
    for k in KOS:
        for an, br in (("kesisim_bayrak_payi", "kesir"), ("kesisim_degisen_payi", "kesir"), ("jaccard", "kesir"),
                       ("kesisim_n", "adet"), ("bayrak_n", "adet"), ("degisen_n", "adet")):
            for s in SEED:
                p = per[(k, s)]
                ekle(id=f"R-ORT-{k}-s{s}-{an}", tur="kosum", metrik=f"h02_h04_{an}", yontem="H02 değişen ∩ H04 bayrak",
                     veri_seti=VERI["train"], kume="train", kosul=k, seed=s, seed_ozeti=f"s{s}", deger=p[an], birim=br,
                     kaynak_dosya=p["src_bay"] + " + " + p["src_in"],
                     kaynak_satir="katlar.npz anahtar bayrak; değişen = argmax(baseline train_tta2) ≠ train_noisy",
                     hipotez="review-1.2")
            ozet(f"A-ORT-{k}-{an}", {s: per[(k, s)][an] for s in SEED}, "%" if br == "kesir" else "adet",
                 100 if br == "kesir" else 1, metrik=f"h02_h04_{an}", yontem="H02 değişen ∩ H04 bayrak",
                 veri_seti=VERI["train"], kume="train", kosul=k, kaynak_dosya="WS/runs/*_h04-cleanlab-*/katlar.npz",
                 kaynak_satir=f"kayıtlar R-ORT-{k}-s*-{an}", turetim="ortalama ± std(ddof=1), 5 seed; "
                 "kesisim_bayrak_payi = |değişen∩bayrak|/|bayrak|; kesisim_degisen_payi = |değişen∩bayrak|/|değişen|; "
                 "jaccard = |∩|/|∪|", hipotez="review-1.2")

    # ================================================================ 3. gürültülü-val ile seçim (5.3 / 9.x)
    def accn(y_, k, an="val_noisy_acc"):
        return acc("val", y_, k, anahtar=an)

    def gon(y_, an):
        d = {k: accn(y_, k, an) for k in GOK}
        return {s: float(np.mean([d[k][s] for k in GOK])) for s in SEED if all(s in d[k] for k in GOK)}

    n_s0 = 0
    for (kume, y_, k, s) in sorted(runs):
        if kume == "val" and k == "sym0":
            m = R("val", y_, k, s)["m"]
            assert m["val_noisy_acc"] == m["val_acc"], (y_, k, s)
            n_s0 += 1
    capraz.append(f"tur1 §4d: sym0'da val_noisy_acc == val_acc ({n_s0} koşum)")
    YV = {"baseline": KOS, "H01": KOS, "H02": KOS, "H04": KOS, "H03": ["asym40"], "H05": ["sym0", "sym40"]}
    for y_, ks in YV.items():
        for k in ks:
            ozet(f"A-VAL-{y_}-{k}-val_noisy_acc", accn(y_, k), "%", 100, metrik="val_noisy_acc", yontem=y_,
                 veri_seti="CIFAR-10 val5k (gürültülü etiket, TTA2)", kume="val", kosul=k,
                 kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_noisy_acc",
                 turetim=f"ortalama ± std(ddof=1); kayıtlar R-VAL-{y_}-{k}-s*-val_noisy_acc", hipotez="review-5.3",
                 **{"not": GVAL_NOT})
        if ks == KOS:
            ozet(f"A-VAL-{y_}-GO-val_noisy_acc", gon(y_, "val_noisy_acc"), "%", 100, metrik="val_noisy_acc", yontem=y_,
                 veri_seti="CIFAR-10 val5k (gürültülü etiket, TTA2)", kume="val", kosul="GO",
                 kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_noisy_acc",
                 turetim="GO = 4 gürültülü koşulun seed-başı ortalaması", hipotez="review-5.3", **{"not": GVAL_NOT})
    # gürültülü-val kıyasları (temiz-val ile aynı aile yapısı: Holm-5 koşul, GO düzeltmesiz)
    CN = {}
    for a, b in (("baseline", "H02"), ("baseline", "H04"), ("H02", "H04"), ("baseline", "H01")):
        res = {k: kiyas(accn(a, k), accn(b, k)) for k in KOS}
        res["GO"] = kiyas(gon(a, "val_noisy_acc"), gon(b, "val_noisy_acc"))
        he, hw = holm([res[k]["pe"] for k in KOS]), holm([res[k]["pw"] for k in KOS])
        for i, k in enumerate(KOS + ["GO"]):
            r = res[k]
            an_ = bool((he[i] < .05 and hw[i] < .05) if i < 5 else (r["pe"] < .05 and r["pw"] < .05))
            CN[(b, a, k)] = dict(d=r["d"], pe=r["pe"], pw=r["pw"], anl=an_)
            ekle(id=f"C-VALN-{b}v{a}-{k}", tur="kiyas", metrik="delta_val_noisy_acc", yontem=b, referans=a,
                 veri_seti="CIFAR-10 val5k (gürültülü etiket, TTA2)", kume="val", kosul=k, n=r["n"],
                 seed_ozeti="s0-4 (n=5, eşleştirilmiş)", deger=round(r["d"], 3), deger_tam=float(r["d"]), birim="puan",
                 delta_std=round(r["d_std"], 3), ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)], p_es=r["pe"],
                 p_W=r["pw"], p_es_holm5=float(he[i]) if i < 5 else None, p_W_holm5=float(hw[i]) if i < 5 else None,
                 anlamli=an_, ust_seed=r["ust"], kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_noisy_acc",
                 turetim="Δ = yöntem − referans (puan); eşleştirilmiş + Welch t; Holm-5 koşul ailesi (GO hariç)",
                 hipotez="review-5.3", **{"not": GVAL_NOT})
    for b, a, ks in (("H03", "baseline", ["asym40"]), ("H05", "H02", ["sym0", "sym40"])):
        for k in ks:
            r = kiyas(accn(a, k), accn(b, k))
            CN[(b, a, k)] = dict(d=r["d"], pe=r["pe"], pw=r["pw"], anl=bool(r["pe"] < .05 and r["pw"] < .05))
            ekle(id=f"C-VALN-{b}v{a}-{k}", tur="kiyas", metrik="delta_val_noisy_acc", yontem=b, referans=a,
                 veri_seti="CIFAR-10 val5k (gürültülü etiket, TTA2)", kume="val", kosul=k, n=r["n"], seed_ozeti="s0-4",
                 deger=round(r["d"], 3), deger_tam=float(r["d"]), birim="puan", delta_std=round(r["d_std"], 3),
                 ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)], p_es=r["pe"], p_W=r["pw"],
                 anlamli=CN[(b, a, k)]["anl"], ust_seed=r["ust"], kaynak_dosya="WS/runs/*/metrics.json",
                 kaynak_satir="anahtar val_noisy_acc", turetim="eşleştirilmiş + Welch t (tek geçit kıyası, düzeltmesiz)",
                 hipotez="review-5.3", **{"not": GVAL_NOT})
    # H01 ΔGap (gürültülü-val)
    dgap = {}
    for an in ("val_acc", "val_noisy_acc"):
        gL, gB = gon("H01", an), gon("baseline", an)
        s0L, s0B = accn("H01", "sym0", an), accn("baseline", "sym0", an)
        gapL = {s: gL[s] - s0L[s] for s in SEED}
        gapB = {s: gB[s] - s0B[s] for s in SEED}
        dv = np.array([(gapL[s] - gapB[s]) * 100 for s in SEED])
        dgap[an] = dict(d=float(dv.mean()), pe=float(stats.ttest_rel(arr(gapL), arr(gapB)).pvalue),
                        pw=float(stats.ttest_ind(arr(gapL), arr(gapB), equal_var=False).pvalue), std=float(dv.std(ddof=1)))
    ekle(id="C-VALN-H01vbaseline-dGap", tur="kiyas", metrik="delta_gap_val_noisy", yontem="H01", referans="baseline",
         veri_seti="CIFAR-10 val5k (gürültülü etiket, TTA2)", kume="val", kosul="GO−sym0", n=5, seed_ozeti="s0-4",
         deger=round(dgap["val_noisy_acc"]["d"], 3), birim="puan", delta_std=round(dgap["val_noisy_acc"]["std"], 3),
         p_es=dgap["val_noisy_acc"]["pe"], p_W=dgap["val_noisy_acc"]["pw"], kaynak_dosya="WS/runs/*/metrics.json",
         kaynak_satir="anahtar val_noisy_acc", turetim="ΔGap = ort_s[(GO_H01−sym0_H01)−(GO_base−sym0_base)], gürültülü-val",
         hipotez="review-5.3", **{"not": GVAL_NOT})
    # temiz-val ΔGap tutarlılık (mevcut C-VAL-H01vbaseline-dGap ile aynı formül)
    assert abs(round(dgap["val_acc"]["d"], 3) - next(x for x in g["kayitlar"] if x["id"] == "C-VAL-H01vbaseline-dGap")["deger"]) < 1e-9

    # sıralama: koşul ve GO düzeyinde (ortalama) + seed düzeyinde
    Y3 = ["baseline", "H02", "H04"]

    def sira(vals):  # büyükten küçüğe; eşitlik → ayrı işaret
        o = sorted(vals, key=lambda t: -t[1])
        return ">".join(n for n, _ in o), any(abs(o[i][1] - o[i + 1][1]) < 1e-12 for i in range(len(o) - 1))

    for k in KOS + ["GO"]:
        def ort(an):
            if k == "GO":
                return [(y_, float(np.mean(list(gon(y_, an).values())))) for y_ in Y3]
            return [(y_, float(np.mean(list(accn(y_, k, an).values())))) for y_ in Y3]
        st, _ = sira(ort("val_acc"))
        sn, _ = sira(ort("val_noisy_acc"))
        ayni_tam, ayni_kaz, esit = 0, 0, 0
        for s in SEED:
            if k == "GO":
                tv = [(y_, gon(y_, "val_acc")[s]) for y_ in Y3]
                nv = [(y_, gon(y_, "val_noisy_acc")[s]) for y_ in Y3]
            else:
                tv = [(y_, accn(y_, k, "val_acc")[s]) for y_ in Y3]
                nv = [(y_, accn(y_, k, "val_noisy_acc")[s]) for y_ in Y3]
            a_, e1 = sira(tv)
            b_, e2 = sira(nv)
            esit += int(e1 or e2)
            ayni_tam += int(a_ == b_)
            ayni_kaz += int(a_.split(">")[0] == b_.split(">")[0])
        ids = [f"A-VAL-{y_}-{k}-acc" for y_ in Y3] + [f"A-VAL-{y_}-{k}-val_noisy_acc" for y_ in Y3]
        ekle(id=f"K-GVAL-siralama-{k}", tur="karar", metrik="siralama_temiz_vs_gurultulu_val", yontem="baseline/H02/H04",
             veri_seti="CIFAR-10 val5k (temiz ↔ gürültülü)", kume="val", kosul=k, seed_ozeti="s0-4 ortalaması",
             deger="aynı" if st == sn else "farklı", birim="kategori", temiz_sira=st, gurultulu_sira=sn,
             secilen_temiz=st.split(">")[0], secilen_gurultulu=sn.split(">")[0],
             kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtarlar val_acc, val_noisy_acc",
             turetim="ortalamaya göre büyükten küçüğe sıra; kaynak " + ", ".join(ids), hipotez="review-5.3",
             **{"not": GVAL_NOT})
        for an, v in (("tam_sira", ayni_tam), ("kazanan", ayni_kaz)):
            ekle(id=f"A-GVAL-seed_{an}_uyumu-{k}", tur="turetilmis", metrik=f"seed_{an}_uyum_orani", yontem="baseline/H02/H04",
                 veri_seti="CIFAR-10 val5k (temiz ↔ gürültülü)", kume="val", kosul=k, seed_ozeti="s0-4", n=5,
                 deger=v / 5, birim="kesir", uyusan_seed=v, esitlik_iceren_seed=esit,
                 kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtarlar val_acc, val_noisy_acc",
                 turetim="seed başına üç yöntemin " + ("tam sırası" if an == "tam_sira" else "birincisi") +
                 " temiz ve gürültülü val'de aynı olan seed sayısı / 5", hipotez="review-5.3", **{"not": GVAL_NOT})

    # kart kararları: ön-kayıtlı kurallar (WS/hipotezler/H0x.md 'Öldürme kuralı'; determinizm kuralı: iki p < .05)
    def kart(h, an):
        def C(a, b, k):
            return kiyas(accn(a, k, an), accn(b, k, an)) if k != "GO" else kiyas(gon(a, an), gon(b, an))
        if h == "H01":
            d = dgap[an]
            kr = "TUT" if (d["d"] <= -0.3 and d["pe"] < .05) else ("ÖLDÜR" if d["d"] > -0.3 else "İNCELE")
            return kr, f"ΔGap {d['d']:+.2f} (p_eş {d['pe']:.3g})"
        if h in ("H02", "H04"):
            g40, rgo, r0 = C("baseline", h, "sym40"), C("baseline", h, "GO"), C("baseline", h, "sym0")
            if g40["d"] <= 0:
                return "ÖLDÜR (geçit)", f"Δsym40 {g40['d']:+.2f}"
            pok = rgo["pe"] < .05 and rgo["pw"] < .05
            if rgo["d"] < 0.3:
                kr = "ÖLDÜR"
            elif pok and r0["d"] >= -0.3:
                kr = "TUT"
            else:
                kr = "İNCELE" + (" (gizli bedel: Δsym0 < −0.3)" if pok else " (p ≥ .05)")
            return kr, f"ΔGO {rgo['d']:+.2f} (p {rgo['pe']:.2g}/{rgo['pw']:.2g}); Δsym0 {r0['d']:+.2f}; Δsym40 {g40['d']:+.2f}"
        if h == "H03":
            r = C("baseline", "H03", "asym40")
            return ("ÖLDÜR (geçit)" if r["d"] <= 0 else "geçit geçti"), f"Δasym40 {r['d']:+.2f} (p {r['pe']:.2g}/{r['pw']:.2g})"
        if h == "H05":
            r0, r40 = C("H02", "H05", "sym0"), C("H02", "H05", "sym40")
            kr = "ÖLDÜR (geçit)" if (r0["d"] <= 0 or r40["d"] <= -1.0) else "geçit geçti"
            return kr, f"Δsym0 {r0['d']:+.2f}, Δsym40 {r40['d']:+.2f} (H02'ye göre)"
        if h == "H04vH02":
            r = C("H02", "H04", "GO")
            kr = ("H04 üstün" if r["d"] > 0 else "H02 üstün") if (r["pe"] < .05 and r["pw"] < .05) else "eş-kazanan (ayrım yok)"
            return kr, f"ΔGO {r['d']:+.2f} (p {r['pe']:.2g}/{r['pw']:.2g})"
    KART_BEKLENEN = {"H01": "ÖLDÜR", "H02": "İNCELE (gizli bedel: Δsym0 < −0.3)", "H03": "ÖLDÜR (geçit)", "H04": "TUT",
                     "H05": "geçit geçti", "H04vH02": "eş-kazanan (ayrım yok)"}
    for h in ("H01", "H02", "H03", "H04", "H05", "H04vH02"):
        kt, at = kart(h, "val_acc")
        kn, an_ = kart(h, "val_noisy_acc")
        assert kt == KART_BEKLENEN[h], (h, kt)   # temiz-val kuralı belgelenen kararı yeniden üretmeli (karar.md)
        ek_u = {}
        if kt != kn:
            ek_u["uyari"] = ("Kural eşikleri (ör. ΔGO ≥ +0.3 puan) temiz-val biriminde ön-kayıtlıdır; gürültülü-val farkları "
                             "simetrik gürültüde (1−ηC/(C−1)) çarpanıyla büzülür (review 5.3), asimetrikte çevirme kuralını "
                             "öğrenen yöntemi ödüllendirebilir. Karar değişimi bu ölçek uyumsuzluğundan ayrı okunmalı: "
                             "anlamlılık durumu için C-VALN-* kayıtlarına bakın.")
        ekle(id=f"K-GVAL-kart-{h}", tur="karar", **ek_u, metrik="kart_karari_gurultulu_val", yontem=h,
             veri_seti="CIFAR-10 val5k (temiz ↔ gürültülü)", kume="val", kosul="kart kuralı", seed_ozeti="s0-4",
             deger="değişmez" if kt == kn else "DEĞİŞİR", birim="kategori", karar_temiz=kt, karar_gurultulu=kn,
             olcut_temiz=at, olcut_gurultulu=an_, kaynak_dosya=f"WS/hipotezler/{h[:3]}.md + WS/runs/*/metrics.json",
             kaynak_satir="'Öldürme kuralı' satırı; anahtarlar val_acc / val_noisy_acc",
             turetim="aynı ön-kayıtlı kural iki ölçüte uygulandı; temiz-val sonucu karar.md ile assert edildi. "
                     "H02/H04 'koşullu ebeveyn/TUT' sonrası eş-kazanan kararı H04vH02 satırında. H05 kartı geçitten sonra "
                     "futility gerekçesiyle kapatıldı (kural dışı).", hipotez="review-5.3", **{"not": GVAL_NOT})

    # ================================================================ 4. eşit-maliyet kıyası (4.2)
    ESIT_NOT = E01_NOT + "; H02 ve baseline 8 epoch koşumları test öncesi val koşumlarıdır."
    for k in ["sym0", "sym40", "asym40"]:
        h02 = arr(acc("val", "H02", k)) * 100
        e16 = arr({s: e01[(16, k, s)]["m"]["val_acc"] for s in SEED}) * 100
        est, se, df, pw = welch_ss([(1, h02), (-1, e16)])
        bt = boot_cells([(1, h02), (-1, e16)])
        pe = float(stats.ttest_rel(h02, e16).pvalue)
        ekle(id=f"C-ESIT-H02vE01ep16-{k}", tur="kiyas", metrik="delta_acc", yontem="H02 (2× hesap: ikinci eğitim geçişi)",
             referans="baseline 16 epoch (E01; 2× hesap: uzun eğitim)", veri_seti=VERI["val"], kume="val", kosul=k, n=5,
             seed_ozeti="s0-4 her hücre (n=5+5; birincil Welch, eşleştirilmiş nominal)", deger=round(est, 3), deger_tam=float(est), birim="puan",
             se_welch=round(se, 3), se_welch_tam=float(se), df_welch=round(df, 2), p_W=pw, p_es=pe, boot95=[round(bt[0], 3), round(bt[1], 3)],
             anlamli=bool(pw < .05 and pe < .05), kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
             turetim=f"Δ = ort(A-VAL-H02-{k}-acc) − ort(A-E01-ep16-{k}-val_acc); Welch-Satterthwaite + bootstrap 20k "
                     "bağımsız hücre (default_rng(0)); anlamlı = Welch ve nominal eşleştirilmiş ikisi de < .05",
             hipotez="review-4.2", **{"not": ESIT_NOT})
        s8 = np.mean([R("val", "baseline", k, s)["m"]["egitim_sure_sn"] for s in SEED])
        s16 = np.mean([e01[(16, k, s)]["m"]["egitim_sure_sn"] for s in SEED])
        ekle(id=f"A-ESIT-E01ep16-{k}-kat", tur="turetilmis", metrik="maliyet_kat", yontem="baseline 16 epoch (E01)",
             veri_seti="CIFAR-10 train45k", kume="val", kosul=k, seed_ozeti="s0-4 ort", deger=round(float(s16 / s8), 3),
             birim="×", kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar egitim_sure_sn",
             turetim=f"ort(A-E01-ep16-{k}-egitim_sure_sn) / ort(A-E01-ep8-{k}-egitim_sure_sn) = {s16:.3f}/{s8:.3f}; "
                     f"H02 karşılığı MAL-H02-{k}-kat", hipotez="review-4.2", **{"not": ESIT_NOT})
        for E_ in (8, 16, 32):
            for an in ("val_acc_notta", "val_acc_notta_en_iyi_epoch_deger"):
                dd = {s: e01[(E_, k, s)]["m"][an] for s in SEED}
                ozet(f"A-E01-ep{E_}-{k}-{an}", dd, "%", 100, metrik=an, yontem=f"baseline {E_} epoch (E01)",
                     veri_seti="CIFAR-10 val5k (temiz, TTA'sız)", kume="val", kosul=k, epoch_butcesi=E_,
                     kaynak_dosya=("WS/runs/*_baseline-%s_s{0..4}/metrics.json" % k if E_ == 8 else
                                   "WS/runs/*_e01-ep%d-%s_s{0..4}/metrics.json" % (E_, k)),
                     kaynak_satir=f"anahtar {an}", turetim="ortalama ± std(ddof=1), 5 seed" +
                     ("; kehanet: temiz-val TTA'sız tepe değeri (yalnız analiz)" if "en_iyi" in an else "; son epoch"),
                     hipotez="review-4.2", **{"not": ESIT_NOT})
        ozet(f"A-VAL-H02-{k}-val_acc_notta", acc("val", "H02", k, anahtar="val_acc_notta"), "%", 100,
             metrik="val_acc_notta", yontem="H02", veri_seti="CIFAR-10 val5k (temiz, TTA'sız)", kume="val", kosul=k,
             kaynak_dosya="WS/runs/*_h02-relabel-*/metrics.json", kaynak_satir="anahtar val_acc_notta",
             turetim="ortalama ± std(ddof=1), 5 seed; son epoch", hipotez="review-4.2")

    # ================================================================ 5. H01 koşul-bağımlı etki (0.1) + F1 Holm tekleştirme (7.1)
    H01NOT = ("H01-kosul grubu: GO'daki +0.02 (C-VAL-H01vbaseline-GO) koşul etkilerinin ortalama-iptalidir; simetrik koşullarda "
              "LS kaldırmak zararlı (sym20 Holm sonrası anlamlı), asimetrikte yön olarak yararlı (anlamsız).")
    rs = {k: kiyas(acc("val", "baseline", k), acc("val", "H01", k)) for k in KOS}
    he, hw = holm([rs[k]["pe"] for k in KOS]), holm([rs[k]["pw"] for k in KOS])
    for i, k in enumerate(KOS):
        r = rs[k]
        ekle(id=f"H01K-{k}", tur="kiyas", grup="H01-kosul", metrik="delta_acc", yontem="H01", referans="baseline",
             veri_seti=VERI["val"], kume="val", kosul=k, n=r["n"], seed_ozeti="s0-4 (n=5, eşleştirilmiş)",
             deger=round(r["d"], 3), deger_tam=float(r["d"]), birim="puan", delta_std=round(r["d_std"], 3),
             ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)], p_es=r["pe"], p_W=r["pw"],
             p_es_holm5=float(he[i]), p_W_holm5=float(hw[i]), anlamli=bool(he[i] < .05 and hw[i] < .05),
             ust_seed=r["ust"], kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
             turetim=f"= C-VAL-H01vbaseline-{k} (aynı Δ ve ham p) + Holm-5 (koşul ailesi, iki test ayrı)",
             hipotez="review-0.1", **({"uyari": H01NOT} if k in ("sym20", "asym40") else {}))
        assert round(r["d"], 3) == next(x for x in g["kayitlar"] if x["id"] == f"C-VAL-H01vbaseline-{k}")["deger"]
    for k in GOK:
        kiyas_kaydi(f"H01K-{k}-train_fit_noisy", acc("val", "baseline", k, anahtar="train_fit_noisy"),
                    acc("val", "H01", k, anahtar="train_fit_noisy"), grup="H01-kosul", metrik="delta_train_fit_noisy",
                    yontem="H01", referans="baseline", veri_seti=VERI["train"], kume="val", kosul=k,
                    seed_ozeti="s0-4 (n=5, eşleştirilmiş)", kaynak_dosya="WS/runs/*/metrics.json",
                    kaynak_satir="anahtar train_fit_noisy",
                    turetim=f"Δ ezber = ort(A-VAL-H01-{k}-train_fit_noisy) − ort(A-VAL-baseline-{k}-train_fit_noisy) [puan]",
                    hipotez="review-0.1")
    # CH: F1 için tek yıldız tanımı — iki test (eşleştirilmiş + Welch), Holm; aile = satırdaki ölçülmüş koşullar;
    # GO sütunu = paneldeki GO kıyasları ailesi.
    for y_, ks in (("H03", ["asym40"]), ("H05", ["sym0", "sym40"])):
        rr = {k: kiyas(acc("val", "baseline", k), acc("val", y_, k)) for k in ks}
        he, hw = holm([rr[k]["pe"] for k in ks]), holm([rr[k]["pw"] for k in ks])
        for i, k in enumerate(ks):
            ekle(id=f"CH-VAL-{y_}vbaseline-{k}", tur="kiyas", metrik="delta_acc", yontem=y_, referans="baseline",
                 veri_seti=VERI["val"], kume="val", kosul=k, n=5, seed_ozeti="s0-4", deger=round(rr[k]["d"], 3), deger_tam=float(rr[k]["d"]),
                 birim="puan", p_es=rr[k]["pe"], p_W=rr[k]["pw"], p_es_holm=float(he[i]), p_W_holm=float(hw[i]),
                 holm_aile=f"{y_} satırı, {len(ks)} ölçülmüş koşul", anlamli=bool(he[i] < .05 and hw[i] < .05),
                 kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
                 turetim=f"= C-VAL-{y_}vbaseline-{k} + Holm-{len(ks)}", hipotez="review-7.1")
    KYD = {x["id"]: x for x in g["kayitlar"]}
    for kume, ys in (("VAL", ["H01", "H02", "H04"]), ("TEST", ["H02", "H04"])):
        cs = [KYD[f"C-{kume}-{y_}vbaseline-GO"] for y_ in ys]
        he, hw = holm([c["p_es"] for c in cs]), holm([c["p_W"] for c in cs])
        for i, (y_, c) in enumerate(zip(ys, cs)):
            ekle(id=f"CH-{kume}-GO-{y_}vbaseline", tur="kiyas", metrik="delta_acc", yontem=y_, referans="baseline",
                 veri_seti=VERI[kume.lower()], kume=kume.lower(), kosul="GO", n=c["n"], seed_ozeti=c["seed_ozeti"],
                 deger=c["deger"], birim="puan", p_es=c["p_es"], p_W=c["p_W"], p_es_holm=float(he[i]),
                 p_W_holm=float(hw[i]), holm_aile=f"{kume.lower()} paneli GO kıyasları ({', '.join(ys)})",
                 anlamli=bool(he[i] < .05 and hw[i] < .05), kaynak_dosya=c["kaynak_dosya"], kaynak_satir=c["kaynak_satir"],
                 turetim=f"= C-{kume}-{y_}vbaseline-GO + Holm-{len(ys)} (F1 tek yıldız tanımı)", hipotez="review-7.1")
