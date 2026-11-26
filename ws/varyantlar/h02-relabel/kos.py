#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H02 — 2-geçişli sert yeniden etiketleme (hipotezler/H02.md). Ebeveyn: baseline-<kosul> (aynı seed).
Tek fark: gerçek koşumun train yükleyicisine verilen etiket dizisi train_noisy yerine
relabel = argmax(<ebeveyn>/preds.npz['train_tta2'], axis=1) olur (train45k split sırası, len 45000).
Reçete, seed, veri (45k), adım (176), val_noisy, ısınma koşumu (rastgele etiket) ebeveynle aynı.

Erişim kısıtı: ebeveyn dizininden YALNIZ preds.npz['train_tta2'] okunur (sha256 kaydedilir). Temiz etiket ve
maske yöntem yolunda okunmaz; relabel_degisen_oran yalnız (relabel, train_noisy) ile hesaplanır.
Yeniden etiketlenmiş kümenin gerçek gürültü oranı DEĞERLENDİRİCİDE (eğitim bittikten sonra) hesaplanır.

  python varyantlar/h02-relabel/kos.py --kosul sym40 --seed 0 --run-dir {RUN_DIR}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import kopru_sarmal as KS  # noqa: E402

import numpy as np  # noqa: E402


def relabel_hesapla(kosul, seed):
    P, ebeveyn, sha = KS.ebeveyn_preds_anahtari(kosul, seed, "train_tta2")
    assert P.shape == (45000, 10), P.shape
    relabel = P.argmax(1).astype(np.int64)
    return relabel, ebeveyn, sha


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kosul"); ap.add_argument("--seed", type=int)
    on, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    relabel, ebeveyn, sha = relabel_hesapla(on.kosul, on.seed)
    train_noisy = KS.egitim_etiketleri(on.kosul, on.seed)
    assert len(relabel) == len(train_noisy) == 45000
    degisen = float((relabel != train_noisy).mean())
    sayac = {"degistirilen_yukleyici": 0}

    def main_kancasi(orig_main, G):
        import torch
        RELABEL = torch.from_numpy(relabel).cuda()
        NOISY = torch.from_numpy(train_noisy).cuda()

        def main(run, model):
            if run == "warmup":  # ısınma: rakip etiketleri zaten rastgele yapar; ebeveynle aynı bırakılır
                return orig_main(run, model)
            kopru_yukleyici = G["CifarLoader"]  # köprünün CifarLoaderKopru'su (run_path'ten sonra atandı)

            def CifarLoaderRelabel(path, train=True, batch_size=500, aug=None):
                L = kopru_yukleyici(path, train=train, batch_size=batch_size, aug=aug)
                if train:
                    assert len(L.labels) == 45000 and torch.equal(L.labels, NOISY), "köprü train_noisy vermedi"
                    L.labels = RELABEL.clone()
                    sayac["degistirilen_yukleyici"] += 1
                return L
            G["CifarLoader"] = CifarLoaderRelabel
            try:
                return orig_main(run, model)
            finally:
                G["CifarLoader"] = kopru_yukleyici
        return main

    def son_islem(rd, kosul, seed, y_tr, **_):
        # DEĞERLENDİRİCİ: temiz etiket burada (eğitimden sonra) kullanılır
        gercek_gurultu = float((relabel != y_tr).mean())
        ilk_gurultu = float((train_noisy != y_tr).mean())
        devrede = int(sayac["degistirilen_yukleyici"] == 1 and (relabel != train_noisy).any())
        m = {"relabel_degisen_oran": degisen, "relabel_gercek_gurultu_orani": gercek_gurultu,
             "train_noisy_gercek_gurultu_orani": ilk_gurultu, "degisiklik_devrede": devrede}
        b = {"relabel_degisen_oran": degisen, "ebeveyn_preds_sha256": sha, "ebeveyn_preds_anahtar": "train_tta2",
             "ebeveyn_run_id_relabel": ebeveyn, "degistirilen_yukleyici": sayac["degistirilen_yukleyici"],
             "degisiklik": "gerçek koşum train etiketi train_noisy → argmax(ebeveyn train_tta2)",
             "not_ezber_metrikleri": "train_fit_* anahtarları köprü tanımıyla ORİJİNAL train_noisy'ye göredir"}
        return m, b

    return KS.kos(argv if argv is not None else sys.argv[1:], "h02-relabel",
                  main_kancasi=main_kancasi, son_islem=son_islem)


if __name__ == "__main__":
    sys.exit(main())
