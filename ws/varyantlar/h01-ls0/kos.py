#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
H01 — LS=0 ablasyonu (hipotezler/H01.md). Ebeveyn: baseline-<kosul> (aynı seed).
Tek fark: rakibin eğitim döngüsündeki F.cross_entropy(..., label_smoothing=0.2, reduction="sum") çağrısı
label_smoothing=0.0 ile yapılır. Yöntem: rakibin global `F` adı, cross_entropy'si label_smoothing'i LS_EGITIM'e
zorlayan bir torch.nn.functional vekiliyle değiştirilir; diğer argümanlar (reduction="sum") aynen geçer.
Isınma koşumu (rastgele etiket) da vekille koşar. Köprünün progress.json izleme kaybı LS 0.2 ile kalır (yalnız izleme).

  python varyantlar/h01-ls0/kos.py --kosul sym40 --seed 0 --run-dir {RUN_DIR}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import kopru_sarmal as KS  # noqa: E402  (PYTORCH_CUDA_ALLOC_CONF'u torch'tan önce ayarlar)

LS_EGITIM = 0.0
LS_IZLEME = 0.2  # köprünün progress.json kaybı (değişmez)


def vekil_cross_entropy_yap(ls_zorla):
    """label_smoothing'i ls_zorla'ya zorlayan cross_entropy. Çağrı sayacı .sayac'ta."""
    import torch.nn.functional as F
    orig = F.cross_entropy

    def cross_entropy(*args, **kw):
        assert len(args) <= 2, "label_smoothing konumsal verilmemeli (rakip anahtar sözcükle veriyor)"
        cross_entropy.sayac += 1
        cross_entropy.gelen_ls.add(kw.get("label_smoothing", 0.0))
        kw["label_smoothing"] = ls_zorla
        return orig(*args, **kw)
    cross_entropy.sayac = 0
    cross_entropy.gelen_ls = set()
    return cross_entropy


def main(argv=None):
    ce = vekil_cross_entropy_yap(LS_EGITIM)

    def rakip_kancasi(G):
        G["F"] = KS.F_vekili("F_vekil_h01_ls0", ce)

    def son_islem(rd, kosul, seed, **_):
        import json
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        beklenen = 2 * int(m["adim_sayisi"])  # ısınma + gerçek koşum, her biri adim_sayisi kez
        devrede = int(ce.sayac == beklenen and ce.gelen_ls == {0.2})
        return ({"ls_egitim": LS_EGITIM, "kayip_vekili_cagri": ce.sayac, "degisiklik_devrede": devrede},
                {"ls_egitim": LS_EGITIM, "ls_izleme_kaybi": LS_IZLEME, "kayip_vekili_cagri": ce.sayac,
                 "rakibin_istedigi_ls": sorted(ce.gelen_ls),
                 "degisiklik": "rakip G['F'] → vekil; cross_entropy label_smoothing 0.2 → 0.0"})

    return KS.kos(argv if argv is not None else sys.argv[1:], "h01-ls0",
                  rakip_kancasi=rakip_kancasi, son_islem=son_islem)


if __name__ == "__main__":
    sys.exit(main())
