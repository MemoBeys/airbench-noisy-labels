#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
nitel_panel.py — nitel panel verisi (makale için sonradan eklendi —.
YALNIZ CPU, YALNIZ CIFAR-10 TRAIN (train45k). test.pt bu süreçte açılamaz (torch.load koruması). Eğitim yok.

Ne üretir gerçek görüntü karoları raster; bütün etiketler LaTeX'te kalır, karoda metin YOK):
  <karo-dir>/<kosul>/<kategori>_<j>.png   32×32 CIFAR train görüntüsü, en-yakın-komşu ile ×4 (128×128), değiştirilmeden
  <veri-dir>/nitel_secim.csv              seçilen her örnek: kosul, seed, kategori, sira, train45k_idx, cifar50k_idx,
                                          gurultulu/gercek/H02 yeni etiket (id + ad), H02 değiştirdi mi, H04 karar (atildi/
                                          tutuldu), H04 kat, öğretmen olasılıkları, karo yolu + sha256
  <veri-dir>/nitel_sayim.csv              her (kosul, kategori) için popülasyon büyüklüğü ve seçilen sayı
  <veri-dir>/nitel_kaynak.json            seçim ölçütü metni, kaynak koşumlar + sha256, tutarlılık denetimleri

Kategoriler (train45k, seed 0; temiz etiket yalnız sınıflandırma için okunur — yöntem kararlarını değiştirmez):
  H02 öz-yeniden etiketleme: yeni = argmax(baseline train_tta2) (varyantlar/h02-relabel/kos.py:relabel_hesapla, aynen)
    h02_duzeltti : gürültülü ≠ gerçek  ve yeni == gerçek
    h02_bozdu    : gürültülü == gerçek ve yeni ≠ gerçek
    h02_atladi   : gürültülü ≠ gerçek  ve yeni == gürültülü
    (yalnız sayım) h02_yanlis_degistirdi: gürültülü ≠ gerçek ve yeni ∉ {gürültülü, gerçek}; h02_dogru_korudu
  H04 cleanlab: h04_atildi = katlar.npz['bayrak'] (runs/*_h04-cleanlab-<kosul>_s0)
SEÇİM ÖLÇÜTÜ (önceden sabit, elle seçim yok): her (kosul, kategori) için popülasyon train45k sırasına göre dizilir,
  numpy.random.default_rng([secim_seed, kosul_no, kategori_no]).choice(N, size=min(n, N), replace=False) ile n örnek
  çekilir; panel sırası çekiliş sırasıdır. kosul_no = KOSULLAR'daki sıra, kategori_no = KATEGORILER'deki sıra.

  env/.venv/bin/python scripts/nitel_panel.py --ws . --veri-dir <M>/figures/data/nitel --karo-dir <M>/figures/tiles/nitel
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "varyantlar" / "h02-relabel"))
sys.path.insert(0, str(WS / "varyantlar" / "_ortak"))
import kopru_sarmal as KS  # noqa: E402
import kos as H02  # noqa: E402  (varyantlar/h02-relabel/kos.py — relabel_hesapla aynen kullanılır)

SINIFLAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
KOSULLAR = ["sym40", "asym40"]
KATEGORILER = ["h02_duzeltti", "h02_bozdu", "h02_atladi", "h04_atildi"]
SAYIM_EK = ["h02_yanlis_degistirdi", "h02_dogru_korudu", "h04_atildi_gurultulu", "h04_atildi_temiz"]


def sha256_bayt(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tek_dizin(desen: str) -> Path:
    c = sorted((WS / "runs").glob(desen))
    assert len(c) == 1, f"runs/{desen} → {len(c)} eşleşme (tam 1 bekleniyor)"
    return c[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ws", default=str(WS))
    ap.add_argument("--veri-dir", required=True)
    ap.add_argument("--karo-dir", required=True)
    ap.add_argument("--seed", type=int, default=0, help="deney seed'i (gürültü + koşumlar)")
    ap.add_argument("--secim-seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--olcek", type=int, default=4)
    a = ap.parse_args()
    assert Path(a.ws).resolve() == WS
    veri, karo = Path(a.veri_dir).resolve(), Path(a.karo_dir).resolve()
    veri.mkdir(parents=True, exist_ok=True); karo.mkdir(parents=True, exist_ok=True)

    import torch
    _orig_load = torch.load

    def korumali_load(f, *x, **kw):  # K5 kilidi: test.pt bu süreçte yüklenemez
        if isinstance(f, (str, os.PathLike)) and Path(f).name == "test.pt":
            raise RuntimeError("K5 KİLİDİ: nitel_panel test.pt yükleyemez")
        return _orig_load(f, *x, **kw)
    torch.load = korumali_load
    from PIL import Image

    train_pt = WS / "data" / "cifar10" / "train.pt"
    d = torch.load(train_pt, map_location="cpu", weights_only=False)
    img50k = d["images"].numpy()             # uint8 NHWC (50000, 32, 32, 3)
    y50k = d["labels"].numpy().astype(np.int64)
    assert img50k.shape == (50000, 32, 32, 3) and img50k.dtype == np.uint8 and list(d["classes"]) == SINIFLAR
    split_yol = WS / "data" / "splits" / "split_seed0.json"
    split = json.loads(split_yol.read_text(encoding="utf-8"))
    tr_idx = np.asarray(split["train_idx"], dtype=np.int64)
    assert len(tr_idx) == 45000
    y_tr = y50k[tr_idx]

    kaynak = {"tarih": datetime.now().isoformat(timespec="seconds"), "betik": "scripts/nitel_panel.py",
              "betik_sha256": sha256_bayt(Path(__file__).read_bytes()), "train_pt_sha256": sha256_bayt(train_pt.read_bytes()),
              "split_sha256": sha256_bayt(split_yol.read_bytes()), "test_seti_kullanildi": False,
              "secim_olcutu": ("Her (koşul, kategori) için popülasyon train45k sırasına göre dizilir; "
                               f"numpy.random.default_rng([{a.secim_seed}, kosul_no, kategori_no]).choice(N, size=min({a.n}, N), "
                               "replace=False) ile örnekler çekilir; panel sırası çekiliş sırasıdır. Elle seçim, 'en çarpıcı' "
                               "seçimi ya da güven eşiği YOK."),
              "kosullar": KOSULLAR, "kategoriler": KATEGORILER, "seed": a.seed, "secim_seed": a.secim_seed, "n": a.n,
              "karo": f"32×32 → {32 * a.olcek}×{32 * a.olcek} en-yakın-komşu (PIL NEAREST), piksel değeri değişmez, metin yok",
              "kosul_detay": {}}
    secim_satir, sayim_satir = [], []

    for kn, kosul in enumerate(KOSULLAR):
        npz = WS / "data" / "noisy" / f"{kosul}_s{a.seed}.npz"
        with np.load(npz) as z:
            noisy = z["train_noisy"].astype(np.int64); mask = z["train_mask"].astype(bool)
        assert (mask == (noisy != y_tr)).all()
        # H02 yeni etiket: H02'nin kendi fonksiyonu (ebeveyn baseline preds.npz['train_tta2'] argmax)
        relabel, eb_id, eb_sha = H02.relabel_hesapla(kosul, a.seed)
        P_ogr, _, _ = KS.ebeveyn_preds_anahtari(kosul, a.seed, "train_tta2")
        P_ogr = P_ogr.astype(np.float64); P_ogr /= P_ogr.sum(1, keepdims=True)
        h02_dir = tek_dizin(f"*_h02-relabel-{kosul}_s{a.seed}")
        h02_m = json.loads((h02_dir / "metrics.json").read_text()); h02_b = json.loads((h02_dir / "kosum_bilgi.json").read_text())
        ok_h02 = {"ebeveyn_preds_sha256_eslesir": h02_b.get("ebeveyn_preds_sha256") == eb_sha,
                  "relabel_degisen_oran_eslesir": abs(float((relabel != noisy).mean()) - h02_m["relabel_degisen_oran"]) < 1e-9,
                  "relabel_gercek_gurultu_eslesir": abs(float((relabel != y_tr).mean()) - h02_m["relabel_gercek_gurultu_orani"]) < 1e-9}
        assert all(ok_h02.values()), ok_h02
        # H04 kararı
        h04_dir = tek_dizin(f"*_h04-cleanlab-{kosul}_s{a.seed}")
        with np.load(h04_dir / "katlar.npz") as z:
            bayrak = z["bayrak"].astype(bool); kat = z["kat"].astype(np.int64)
        h04_m = json.loads((h04_dir / "metrics.json").read_text())
        ok_h04 = {"n_kalan_eslesir": int((~bayrak).sum()) == int(h04_m["n_kalan"]), "uzunluk_45000": len(bayrak) == 45000}
        assert all(ok_h04.values()), ok_h04

        pop = {"h02_duzeltti": mask & (relabel == y_tr), "h02_bozdu": ~mask & (relabel != y_tr),
               "h02_atladi": mask & (relabel == noisy), "h04_atildi": bayrak,
               "h02_yanlis_degistirdi": mask & (relabel != noisy) & (relabel != y_tr), "h02_dogru_korudu": ~mask & (relabel == y_tr),
               "h04_atildi_gurultulu": bayrak & mask, "h04_atildi_temiz": bayrak & ~mask}
        assert (pop["h02_duzeltti"] | pop["h02_atladi"] | pop["h02_yanlis_degistirdi"]).sum() == mask.sum()
        assert (pop["h02_bozdu"] | pop["h02_dogru_korudu"]).sum() == (~mask).sum()
        (karo / kosul).mkdir(exist_ok=True)
        for kat_no, ad in enumerate(KATEGORILER):
            idx = np.flatnonzero(pop[ad])
            N = len(idx)
            rng = np.random.default_rng([a.secim_seed, kn, kat_no])
            sec = idx[rng.choice(N, size=min(a.n, N), replace=False)] if N else np.array([], dtype=np.int64)
            sayim_satir.append({"kosul": kosul, "seed": a.seed, "kategori": ad, "populasyon_n": N,
                                "populasyon_oran_45k": round(N / 45000, 6), "secilen_n": len(sec)})
            for j, i in enumerate(sec):
                i50 = int(tr_idx[i])
                im = Image.fromarray(img50k[i50]).resize((32 * a.olcek, 32 * a.olcek), Image.NEAREST)
                buf = io.BytesIO(); im.save(buf, format="PNG", optimize=False)
                b = buf.getvalue()
                yol = karo / kosul / f"{ad}_{j}.png"
                yol.write_bytes(b)
                assert np.array_equal(np.asarray(Image.open(io.BytesIO(b)))[::a.olcek, ::a.olcek], img50k[i50])
                yn, yg, yr = int(noisy[i]), int(y_tr[i]), int(relabel[i])
                secim_satir.append({
                    "kosul": kosul, "seed": a.seed, "kategori": ad, "sira": j, "train45k_idx": int(i), "cifar50k_idx": i50,
                    "gurultulu_etiket": yn, "gurultulu_ad": SINIFLAR[yn], "gercek_etiket": yg, "gercek_ad": SINIFLAR[yg],
                    "h02_yeni_etiket": yr, "h02_yeni_ad": SINIFLAR[yr], "h02_degistirdi": int(yr != yn),
                    "etiket_gurultulu_mu": int(mask[i]), "h04_karar": "atildi" if bayrak[i] else "tutuldu", "h04_kat": int(kat[i]),
                    "ogretmen_p_yeni": round(float(P_ogr[i, yr]), 4), "ogretmen_p_gurultulu": round(float(P_ogr[i, yn]), 4),
                    "ogretmen_p_gercek": round(float(P_ogr[i, yg]), 4),
                    "karo": str(yol.relative_to(karo.parents[1])) if len(karo.parents) > 1 else str(yol),
                    "karo_sha256": sha256_bayt(b)})
        for ad in SAYIM_EK:
            N = int(pop[ad].sum())
            sayim_satir.append({"kosul": kosul, "seed": a.seed, "kategori": ad, "populasyon_n": N,
                                "populasyon_oran_45k": round(N / 45000, 6), "secilen_n": 0})
        kaynak["kosul_detay"][kosul] = {
            "gurultu_npz": str(npz.relative_to(WS)), "gurultu_npz_sha256": sha256_bayt(npz.read_bytes()),
            "baseline_ogretmen_run": eb_id, "baseline_preds_sha256": eb_sha, "h02_run": h02_dir.name, "h04_run": h04_dir.name,
            "h04_katlar_sha256": sha256_bayt((h04_dir / "katlar.npz").read_bytes()),
            "denetim_h02": ok_h02, "denetim_h04": ok_h04, "n_gurultulu": int(mask.sum()), "n_h04_bayrak": int(bayrak.sum())}

    def yaz_csv(yol, satirlar):
        with open(yol, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(satirlar[0])); w.writeheader(); w.writerows(satirlar)
    yaz_csv(veri / "nitel_secim.csv", secim_satir)
    yaz_csv(veri / "nitel_sayim.csv", sayim_satir)
    (veri / "nitel_kaynak.json").write_text(json.dumps(kaynak, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[nitel_panel] {len(secim_satir)} karo → {karo}; tablolar → {veri}")
    for r in sayim_satir:
        print(f"  {r['kosul']:7s} {r['kategori']:24s} N={r['populasyon_n']:6d} seçilen={r['secilen_n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
