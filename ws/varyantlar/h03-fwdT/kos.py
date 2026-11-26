#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H03 — Forward kayıp düzeltmesi, Patrini T̂ (hipotezler/H03.md). Ebeveyn: baseline-<kosul> (aynı seed).
Tek fark: eğitim kaybı LS-CE(ỹ, p) yerine LS-CE(ỹ, T̂ᵀp): rakibin global `F` adı vekille değişir; vekilin
cross_entropy'si  p = softmax(outputs.float()), q = (p @ T̂).clamp_min(1e-7),
hedef = (1-ls)·onehot + ls/10, kayıp = -(hedef·log q).sum()  (reduction="sum" korunur; ls = rakibin verdiği 0.2).
T̂: ebeveynin preds.npz['train_notta'] (train45k in-sample TTA'sız softmax) → her sınıf i için P[:, i]'nin
97. persentiline en yakın train örneği x̄_i, T̂[i,:] = P[x̄_i,:], satır-normalize (Patrini 2017 §5.1).
Ebeveyn dizininden YALNIZ train_notta okunur. Isınma koşumu da aynı vekille koşar.
KEHANET T (temiz etiketle T) bu dosyada YOK — onaylı değil.

  python varyantlar/h03-fwdT/kos.py --kosul asym40 --seed 0 --run-dir {RUN_DIR}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import kopru_sarmal as KS  # noqa: E402

import numpy as np  # noqa: E402

PERSENTIL = 97.0
CLAMP = 1e-7


def T_hat_tahmin(P, persentil=PERSENTIL):
    """Patrini %97-persentil çapa tahmincisi (kart uygulama notu). P: (N, C) olasılık."""
    P = np.asarray(P, dtype=np.float64)
    C = P.shape[1]
    T = np.zeros((C, C))
    capa = []
    for i in range(C):
        esik = np.percentile(P[:, i], persentil)
        j = int(np.argmin(np.abs(P[:, i] - esik)))
        capa.append(j)
        T[i] = P[j]
    T /= T.sum(1, keepdims=True)
    return T, capa


def vekil_cross_entropy_yap(T_np):
    import torch
    import torch.nn.functional as F
    T = torch.tensor(T_np, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")

    def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None,
                      reduction="mean", label_smoothing=0.0):
        assert weight is None and size_average is None and reduce is None
        cross_entropy.sayac += 1
        p = torch.softmax(input.float(), dim=1)
        q_ham = p @ T.to(p.device)
        cross_entropy.clamp_sayisi += (q_ham < CLAMP).sum()  # cihazda biriktir (senkron yok; tanı amaçlı)
        cross_entropy.q_sayisi += q_ham.numel()
        q = q_ham.clamp_min(CLAMP)
        C = input.shape[1]
        hedef = (1.0 - label_smoothing) * F.one_hot(target, C).float() + label_smoothing / C
        kayip = -(hedef * q.log()).sum(1)
        cross_entropy.sonlu_degil |= ~torch.isfinite(kayip).all()  # cihazda biriktir (senkron yok)
        if reduction == "sum":
            return kayip.sum()
        if reduction == "mean":
            return kayip.mean()
        return kayip
    cross_entropy.sayac = 0
    cross_entropy.sonlu_degil = torch.zeros((), dtype=torch.bool, device=T.device)
    cross_entropy.clamp_sayisi = torch.zeros((), dtype=torch.int64, device=T.device)
    cross_entropy.q_sayisi = 0
    return cross_entropy


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--kosul"); ap.add_argument("--seed", type=int)
    on, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    P, ebeveyn, sha = KS.ebeveyn_preds_anahtari(on.kosul, on.seed, "train_notta")
    assert P.shape == (45000, 10), P.shape
    T_hat, capa = T_hat_tahmin(P)
    ce_kutu = {}

    def rakip_kancasi(G):
        ce = vekil_cross_entropy_yap(T_hat)
        ce_kutu["ce"] = ce
        G["F"] = KS.F_vekili("F_vekil_h03_fwdT", ce)

    def son_islem(rd, kosul, seed, y_tr, **_):
        import json
        ce = ce_kutu["ce"]
        np.save(rd / "T_hat.npy", T_hat)
        m0 = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        sonlu = not bool(ce.sonlu_degil.item())
        devrede = int(ce.sayac == 2 * int(m0["adim_sayisi"]) and not np.allclose(T_hat, np.eye(10)))
        # DEĞERLENDİRİCİ: gerçekleşen geçiş matrisi (temiz etiket burada, eğitimden sonra)
        noisy = KS.egitim_etiketleri(kosul, seed)
        Tg = np.zeros((10, 10))
        for i in range(10):
            mi = y_tr == i
            Tg[i] = np.bincount(noisy[mi], minlength=10) / mi.sum()
        ciftler = [(9, 1), (2, 0), (4, 7), (3, 5), (5, 3)]
        m = {"T_hat_kosegen_ort": float(np.diag(T_hat).mean()),
             "T_hat_cevirme_ort5": float(np.mean([T_hat[s, t] for s, t in ciftler])),
             "T_gercek_kosegen_ort": float(np.diag(Tg).mean()),
             "T_gercek_cevirme_ort5": float(np.mean([Tg[s, t] for s, t in ciftler])),
             "T_hat_fro_fark": float(np.linalg.norm(T_hat - Tg)),
             "egitim_kaybi_sonlu": int(sonlu),
             "clamp_orani": float(ce.clamp_sayisi.item()) / max(1, ce.q_sayisi), "kayip_vekili_cagri": ce.sayac, "degisiklik_devrede": devrede}
        b = {"T_hat": T_hat.round(6).tolist(), "T_hat_capa_indeksleri": capa, "persentil": PERSENTIL,
             "clamp": CLAMP, "ebeveyn_preds_sha256": sha, "ebeveyn_preds_anahtar": "train_notta",
             "ebeveyn_run_id_T": ebeveyn, "kayip_vekili_cagri": ce.sayac,
             "degisiklik": "rakip G['F'] → vekil; LS-CE(ỹ,p) → LS-CE(ỹ, T̂ᵀp), T̂ ebeveyn train_notta'dan"}
        if not sonlu:
            print("[h03-fwdT] UYARI: eğitim kaybında NaN/inf görüldü (kart öldürme kuralı 4)")
        return m, b

    return KS.kos(argv if argv is not None else sys.argv[1:], "h03-fwdT",
                  rakip_kancasi=rakip_kancasi, son_islem=son_islem)


if __name__ == "__main__":
    sys.exit(main())
