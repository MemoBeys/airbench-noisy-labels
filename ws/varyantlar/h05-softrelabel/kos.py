#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H05 — yumuşak yeniden etiketleme (hipotezler/H05.md). Ebeveyn: h02-relabel-<kosul> (aynı seed).
Tek fark (H02'ye göre): eğitim hedefi onehot(argmax(q)) yerine q'nun kendisi. q = aynı (koşul, seed) baseline koşumunun
preds.npz['train_tta2'] (float16) → float32, satır-normalize. Rakibin kaybı aynen: F.cross_entropy(..., label_smoothing=0.2,
reduction="sum"); PyTorch olasılık-hedef semantiğiyle etkin hedef 0.8·q + 0.02. Öğretmen, reçete, seed, 45k, 176 adım,
val_noisy ve ısınma H02 ile aynı.

Uygulama (kart uygulama notu, rakip döngüsü değişmeden):
  1. Gerçek koşumda train yükleyicisinin labels'ı indeks taşıyıcı olur: torch.arange(45000).
  2. Yükleyicinin sınıfı, __iter__'i saran bir alt sınıfa çevrilir: üst sınıfın verdiği (img, idx) için KANAL["soft"]=SOFT[idx]
     atanır ve (img, HARD[idx]) verilir → rakibin train_acc satırı H02 ile aynı anlamı taşır.
  3. Rakibin global F'i vekille değiştirilir; vekil cross_entropy KANAL doluysa orijinal F.cross_entropy(input,
     soft.to(input.dtype), label_smoothing=<rakibin verdiği 0.2>, reduction=<"sum">) çağırır ve kanalı boşaltır.
  4. Isınmada kanal kapalı (vekil olduğu gibi geçirir).
Erişim: ebeveyn (baseline) dizininden YALNIZ preds.npz['train_tta2']. Temiz etiket/maske yalnız son_islem'de (değerlendirici).

  python varyantlar/h05-softrelabel/kos.py --kosul sym0 --seed 0 --run-dir {RUN_DIR}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h02-relabel"))
import kopru_sarmal as KS  # noqa: E402

import numpy as np  # noqa: E402

LS_BEKLENEN = 0.2


def ogretmen_hedefleri(kosul, seed):
    """SOFT (45000×10 float32, satır-normalize), HARD (= H02 relabel), ebeveyn run id, preds sha256."""
    P16, ebeveyn, sha = KS.ebeveyn_preds_anahtari(kosul, seed, "train_tta2")
    assert P16.shape == (45000, 10) and P16.dtype == np.float16, (P16.shape, P16.dtype)
    soft = P16.astype(np.float32)
    soft /= soft.sum(1, keepdims=True)
    hard = soft.argmax(1).astype(np.int64)
    relabel_h02 = P16.argmax(1).astype(np.int64)  # H02 kos.py relabel_hesapla ile aynı ifade
    if not np.array_equal(hard, relabel_h02):  # kart: eşitlik bozulursa argmax float16 üzerinden
        hard = relabel_h02
    assert np.array_equal(hard, relabel_h02), "HARD != H02 relabel"
    # HARD her satırda SOFT'un bir maksimumu mu (eşitlik/tie güvenli)
    assert (soft[np.arange(45000), hard] == soft.max(1)).all()
    return soft, hard, ebeveyn, sha


def vekil_cross_entropy_yap(KANAL, sayac):
    import torch
    import torch.nn.functional as F
    orig = F.cross_entropy

    def cross_entropy(input, target, *args, **kw):
        soft = KANAL.pop("soft", None)
        if soft is None:
            sayac["gecis"] += 1
            return orig(input, target, *args, **kw)
        assert not args, "rakip argümanları anahtar sözcükle veriyor"
        ls, red = kw.get("label_smoothing", 0.0), kw.get("reduction", "mean")
        assert ls == LS_BEKLENEN and red == "sum" and set(kw) <= {"label_smoothing", "reduction"}, kw
        assert target.dim() == 1 and target.shape[0] == soft.shape[0] == input.shape[0]
        # target, soft'un bir argmax'ı olmalı (eşleşme denetimi; tie güvenli)
        assert bool((soft.gather(1, target[:, None]).squeeze(1) == soft.max(1).values).all()), "soft/target eşleşmesi bozuk"
        sayac["yumusak"] += 1
        return orig(input, soft.to(input.dtype), label_smoothing=ls, reduction=red)
    return cross_entropy


def yumusak_yukleyici_sinifi(Taban, KANAL, SOFT_gpu, HARD_gpu):
    class YumusakYukleyici(Taban):
        def __iter__(self):
            for img, idx in super().__iter__():
                KANAL["soft"] = SOFT_gpu[idx]
                yield img, HARD_gpu[idx]
    return YumusakYukleyici


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kosul"); ap.add_argument("--seed", type=int)
    on, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    soft, hard, ebeveyn, sha = ogretmen_hedefleri(on.kosul, on.seed)
    train_noisy = KS.egitim_etiketleri(on.kosul, on.seed)
    assert len(hard) == len(train_noisy) == 45000
    ent = -(soft * np.log(np.clip(soft, 1e-12, None))).sum(1)
    hedef_entropi_ort = float(ent.mean())
    KANAL = {}
    sayac = {"yumusak": 0, "gecis": 0, "degistirilen_yukleyici": 0}
    ce = vekil_cross_entropy_yap(KANAL, sayac)

    def rakip_kancasi(G):
        G["F"] = KS.F_vekili("F_vekil_h05_soft", ce)

    def main_kancasi(orig_main, G):
        import torch
        SOFT_gpu = torch.from_numpy(soft).cuda()
        HARD_gpu = torch.from_numpy(hard).cuda()
        NOISY = torch.from_numpy(train_noisy).cuda()

        def main(run, model):
            if run == "warmup":  # ısınma ebeveynle (H02) aynı; kanal kapalı
                return orig_main(run, model)
            kopru_yukleyici = G["CifarLoader"]

            def CifarLoaderSoft(path, train=True, batch_size=500, aug=None):
                L = kopru_yukleyici(path, train=train, batch_size=batch_size, aug=aug)
                if train:
                    assert len(L.labels) == 45000 and torch.equal(L.labels, NOISY), "köprü train_noisy vermedi"
                    L.labels = torch.arange(45000, device=L.labels.device)  # indeks taşıyıcı
                    L.__class__ = yumusak_yukleyici_sinifi(type(L), KANAL, SOFT_gpu, HARD_gpu)
                    sayac["degistirilen_yukleyici"] += 1
                return L
            G["CifarLoader"] = CifarLoaderSoft
            try:
                return orig_main(run, model)
            finally:
                G["CifarLoader"] = kopru_yukleyici
                KANAL.clear()
        return main

    def son_islem(rd, kosul, seed, y_tr, **_):
        import json
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        adim = int(m["adim_sayisi"])
        with np.load(rd / "preds.npz") as P:
            ogr = P["train_tta2"].astype(np.float32).argmax(1)
        uyusmazlik = float((ogr != hard).mean())
        # DEĞERLENDİRİCİ: temiz etiket burada (eğitimden sonra)
        bozulan = (train_noisy == y_tr) & (hard != y_tr)  # öğretmenin doğru etiketi kendi hatasına çevirdiği örnekler
        duzeltilen = (train_noisy != y_tr) & (hard == y_tr)
        devrede = int(sayac["degistirilen_yukleyici"] == 1 and sayac["yumusak"] == adim and adim > 0)
        mm = {"degisiklik_devrede": devrede, "yumusak_kayip_cagri": sayac["yumusak"], "gecis_kayip_cagri": sayac["gecis"],
              "hedef_entropi_ort": hedef_entropi_ort, "ogrenci_ogretmen_argmax_uyusmazligi": uyusmazlik,
              "hedef_argmax_degisen_oran": float((hard != train_noisy).mean()),
              "hedef_argmax_gercek_gurultu_orani": float((hard != y_tr).mean()),
              "train_noisy_gercek_gurultu_orani": float((train_noisy != y_tr).mean()),
              "ogretmen_bozdugu_n": int(bozulan.sum()),
              "ogretmen_bozdugu_ogrenci_dogru": float((ogr[bozulan] == y_tr[bozulan]).mean()) if bozulan.any() else float("nan"),
              "ogretmen_duzelttigi_n": int(duzeltilen.sum()),
              "ogretmen_duzelttigi_ogrenci_dogru": float((ogr[duzeltilen] == y_tr[duzeltilen]).mean()) if duzeltilen.any() else float("nan")}
        h02 = sorted((KS.WS / "runs").glob(f"*_h02-relabel-{kosul}_s{seed}"))
        assert len(h02) == 1, f"H02 ebeveyni çözülemedi: runs/*_h02-relabel-{kosul}_s{seed} → {len(h02)} eşleşme"
        mm["ebeveyn_run_id"] = h02[0].name  # kart: ebeveyn h02-relabel (öğretmen = baseline, ayrı alan)
        mm["ogretmen_run_id"] = ebeveyn
        if kosul == "sym0":
            mm["sym0_bozulan_313_ogrenci_dogru"] = mm["ogretmen_bozdugu_ogrenci_dogru"]
        mm = {k: v for k, v in mm.items() if not (isinstance(v, float) and v != v)}
        b = {"hedef": "yumusak_q_tta2", "ls_egitim": LS_BEKLENEN, "ebeveyn_preds_sha256": sha,
             "ebeveyn_preds_anahtar": "train_tta2", "ogretmen_run_id": ebeveyn, "hedef_entropi_ort": hedef_entropi_ort,
             "yumusak_kayip_cagri": sayac["yumusak"], "gecis_kayip_cagri": sayac["gecis"],
             "degistirilen_yukleyici": sayac["degistirilen_yukleyici"],
             "degisiklik": "gerçek koşum kaybı: CE(LS0.2, sert argmax(q)) → CE(LS0.2, q yumuşak; etkin 0.8q+0.02); "
                           "yükleyici indeks taşıyıcı + F vekili",
             "ebeveyn_varyant": f"h02-relabel-{kosul}", "ebeveyn_run_id": h02[0].name,
             "not_ezber_metrikleri": "train_fit_* anahtarları köprü tanımıyla ORİJİNAL train_noisy'ye göredir"}
        return mm, b

    return KS.kos(argv if argv is not None else sys.argv[1:], "h05-softrelabel",
                  rakip_kancasi=rakip_kancasi, main_kancasi=main_kancasi, son_islem=son_islem)


if __name__ == "__main__":
    sys.exit(main())
