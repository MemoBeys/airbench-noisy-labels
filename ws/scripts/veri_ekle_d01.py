#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
veri_ekle_d01.py — D01 (hipotezler/D01.md "Uygulama ve veri-hazırlık notu") için YALNIZ EKLEME:
  data/noisy/sym0_s{5..9}.npz üretilir ve data_manifest.json → gurultu.kosullar'a 5 girdi EKLENİR.
  veri_hazirla.py BAŞTAN KOŞULMAZ; mevcut 30 npz ve manifest girdileri değişmez (öncesi/sonrası sha256 karşılaştırılır).

Üretim veri_hazirla.py'nin gürültü döngüsüyle aynı kod yoludur (gurultu.gurultu_uygula(y, "sym", 0.0, s, parça), aynı np.savez
anahtar sırası, aynı manifest alanları). sym0'da gürültü fonksiyonu seed'den bağımsızdır (oran 0 → etiket aynen, mask False).
"Aynı koşulda farklı seed'ler farklı mı?" denetimi (veri_hazirla.py:206) sym0 için zaten muaf (oran == 0 → continue).

Sağlamalar (D01 sağlama (3)): yeni dosyaların train_noisy/val_noisy'si sym0_s0.npz ile birebir aynı; mask tümüyle False;
train_noisy == temiz train45k; split_sha256 split dosyasıyla aynı. Ayrıca sym0_s0'ın dizi içeriği bu kod yoluyla birebir
yeniden üretilir (dosya sha256'sı zip zaman damgası nedeniyle farklı olabilir; dizi eşitliği esas).

  WS/env/.venv/bin/python -I WS/scripts/veri_ekle_d01.py --ws WS [--yaz]
"""
import argparse, copy, hashlib, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gurultu as G  # noqa: E402
import torch  # noqa: E402

YENI_SEEDLER = [5, 6, 7, 8, 9]


def file_hash(path, algo="sha256"):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def class_counts(labels, n=10):
    return np.bincount(labels, minlength=n).astype(int).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    ap.add_argument("--yaz", action="store_true", help="dosyaları ve manifest'i yaz (yoksa yalnız kuru denetim)")
    a = ap.parse_args()
    ws = os.path.abspath(a.ws)
    dd = os.path.join(ws, "data"); ndir = os.path.join(dd, "noisy")
    mpath = os.path.join(dd, "data_manifest.json")
    M = json.load(open(mpath, encoding="utf-8"))
    M_once = copy.deepcopy(M)
    mevcut = sorted(f for f in os.listdir(ndir) if f.endswith(".npz"))
    sha_once = {f: file_hash(os.path.join(ndir, f)) for f in mevcut}
    assert len(mevcut) == 30, mevcut
    for f, h in sha_once.items():  # mevcut dosyalar manifest ile tutarlı mı
        assert M["gurultu"]["kosullar"][f[:-4]]["npz_sha256"] == h, f
    for s in YENI_SEEDLER:
        assert f"sym0_s{s}" not in M["gurultu"]["kosullar"], f"sym0_s{s} manifestte zaten var"
        assert not os.path.exists(os.path.join(ndir, f"sym0_s{s}.npz")), f"sym0_s{s}.npz zaten var"

    # veri: temiz etiketler + split (veri_hazirla.py ile aynı kaynak)
    spath = os.path.join(dd, "splits", "split_seed0.json")
    ssha = file_hash(spath)
    assert ssha == M["split"]["sha256_file"]
    split = json.load(open(spath))
    tr_y = torch.load(os.path.join(dd, "cifar10", "train.pt"), map_location="cpu", weights_only=True)["labels"].numpy().astype(np.int64)
    ytr, yva = tr_y[np.asarray(split["train_idx"])], tr_y[np.asarray(split["val_idx"])]

    # sym0_s0'ın dizi içeriği bu kod yoluyla birebir mi?
    with np.load(os.path.join(ndir, "sym0_s0.npz")) as z0:
        ref = {k: z0[k] for k in z0.files}
    n0, m0 = G.gurultu_uygula(ytr, "sym", 0.0, 0, "train"); v0, mv0 = G.gurultu_uygula(yva, "sym", 0.0, 0, "val")
    assert np.array_equal(ref["train_noisy"], n0) and np.array_equal(ref["val_noisy"], v0)
    assert np.array_equal(ref["train_mask"], m0) and np.array_equal(ref["val_mask"], mv0)
    assert str(ref["split_sha256"]) == ssha
    print("sym0_s0 dizileri bu kod yoluyla birebir yeniden üretildi: EVET")

    Texp = G.beklenen_matris("sym", 0.0)
    yeni = {}
    for s in YENI_SEEDLER:
        ntr, mtr = G.gurultu_uygula(ytr, "sym", 0.0, s, "train")
        nva, mva = G.gurultu_uygula(yva, "sym", 0.0, s, "val")
        ntr2, _ = G.gurultu_uygula(ytr, "sym", 0.0, s, "train")
        assert np.array_equal(ntr, ntr2)
        # D01 sağlama (3): sym0_s0 ile birebir aynı ve temiz
        assert np.array_equal(ntr, ref["train_noisy"]) and np.array_equal(nva, ref["val_noisy"]), "sym0 seed'e bağlı çıktı!"
        assert np.array_equal(ntr, ytr) and np.array_equal(nva, yva) and not mtr.any() and not mva.any()
        name = f"sym0_s{s}"
        p = os.path.join(ndir, name + ".npz")
        if a.yaz:
            tmp = p + ".tmp.npz"
            np.savez(tmp, train_noisy=ntr, val_noisy=nva, mask=np.concatenate([mtr, mva]), train_mask=mtr, val_mask=mva,
                     split_sha256=np.array(ssha), kosul=np.array(name))
            os.replace(tmp, p)
            with np.load(p) as z:  # geri okuma: anahtarlar/dtype/şekil sym0_s0 ile aynı
                assert z.files == list(ref.keys()), (z.files, list(ref.keys()))
                for k in z.files:
                    if k == "kosul":
                        assert str(z[k]) == name
                    else:
                        assert z[k].dtype == ref[k].dtype and z[k].shape == ref[k].shape and np.array_equal(z[k], ref[k]), k
        Ttr, Ctr = G.gecis_matrisi(ytr, ntr)
        Tva, Cva = G.gecis_matrisi(yva, nva)
        per_cls_tr = (1 - np.diag(Ttr))
        yeni[name] = {
            "tip": "sym", "oran": 0.0, "seed": s, "npz_sha256": file_hash(p) if a.yaz else None,
            "train_bozulan": int(mtr.sum()), "train_oran": float(mtr.mean()),
            "val_bozulan": int(mva.sum()), "val_oran": float(mva.mean()),
            "train_sinif_bozulma_min": float(per_cls_tr.min()), "train_sinif_bozulma_max": float(per_cls_tr.max()),
            "train_T_maxabs_sapma": float(np.abs(Ttr - Texp).max()),
            "val_T_maxabs_sapma": float(np.abs(Tva - Texp).max()),
            "train_T_sayim": Ctr.tolist(), "val_T_sayim": Cva.tolist(),
            "noisy_dagilim_train": class_counts(ntr), "noisy_dagilim_val": class_counts(nva),
            "ek_kaydi": "D01 eki (2026-10-09,scripts/veri_ekle_d01.py); veri_hazirla.py yeniden koşulmadı",
        }
        # mevcut sym0_s0 girdisiyle alan alan aynı olmalı (seed, sha ve ek_kaydi hariç)
        r0 = M["gurultu"]["kosullar"]["sym0_s0"]
        for k, v in r0.items():
            if k not in ("seed", "npz_sha256"):
                assert yeni[name][k] == v, (name, k)
    if not a.yaz:
        print("kuru denetim tamam (--yaz verilmedi)"); return 0

    for k, v in yeni.items():
        M["gurultu"]["kosullar"][k] = v
    M["gurultu"]["ek_d01"] = {"tarih": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "betik": "scripts/veri_ekle_d01.py",
                             "eklenen": list(yeni), "dosya_sayisi_ek_sonrasi": 30 + len(yeni),
                             "not": "Yalnız ekleme. 'dosya_sayisi' alanı K2 değeridir (30) ve değiştirilmedi. "
                                    "sym0 seed'den bağımsızdır: train_noisy/val_noisy sym0_s0 ile birebir aynı, mask False."}
    tmp = mpath + ".tmp"
    with open(tmp, "w") as f:
        json.dump(M, f, indent=1, ensure_ascii=False)
    os.replace(tmp, mpath)

    # öncesi/sonrası: mevcut 30 dosya ve manifest'in mevcut tüm alanları değişmedi
    M2 = json.load(open(mpath, encoding="utf-8"))
    sha_sonra = {f: file_hash(os.path.join(ndir, f)) for f in mevcut}
    assert sha_sonra == sha_once, "mevcut npz dosyaları değişti!"
    for k in M_once:
        if k != "gurultu":
            assert M2[k] == M_once[k], k
    for k in M_once["gurultu"]:
        if k != "kosullar":
            assert M2["gurultu"][k] == M_once["gurultu"][k], k
    for k, v in M_once["gurultu"]["kosullar"].items():
        assert M2["gurultu"]["kosullar"][k] == v, k
    assert set(M2["gurultu"]["kosullar"]) - set(M_once["gurultu"]["kosullar"]) == set(yeni)
    print("öncesi/sonrası: mevcut 30 npz sha256 AYNI; manifest'in mevcut tüm alanları AYNI; eklenen:", list(yeni))
    for k, v in yeni.items():
        print(f"| {k} | {v['npz_sha256']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
