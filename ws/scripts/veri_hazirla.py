"""K2 veri hazırlama — konu 2.7 (airbench94 x gürültülü etiket, CIFAR-10).

Kullanım (WS kökünden bağımsız):
    WS/env/.venv/bin/python -I WS/scripts/veri_hazirla.py --ws WS

Adımlar:
  1. WS/data/cifar10/cifar-10-python.tar.gz bütünlüğü (boyut + resmî MD5 + üye MD5'leri; torchvision değerleri).
  2. Tar'dan (torchvision ile aynı kod yolu: pickle latin1, reshape(-1,3,32,32).transpose(0,2,3,1))
     train 50k / test 10k -> airbench CifarLoader biçimi {"images": uint8 NHWC, "labels": int64, "classes": list}
     WS/data/cifar10/{train,test}.pt. Dosya zaten varsa (K1 duman testi üretmiş olabilir) içerik karşılaştırılır,
     üzerine yazılmaz.
  3. Split: 50k -> 45k train + 5k val, sınıf-dengeli (500/sınıf), seed=0 -> WS/data/splits/split_seed0.json (+.sha256).
  4. Gürültü: gurultu.KOSULLAR x gurultu.SEEDLER -> WS/data/noisy/<tip><oran>_s<seed>.npz + doğrulama.
  5. Sızıntı: train/val/test piksel-bayt hash çakışmaları.
  6. WS/data/data_manifest.json (tüm sayılar) + stdout'a manifest tabloları (markdown).
Test kümesine yalnız sayım/hash için bakılır; hiçbir dönüşüm uygulanmaz.
"""
import argparse, hashlib, io, json, os, pickle, sys, tarfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I altında gurultu.py için
import gurultu as G  # noqa: E402
import torch  # noqa: E402

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
TGZ_MD5 = "c58f30108f718f92721af3b95e74349a"
TGZ_SIZE = 170498071
MEMBER_MD5 = {  # torchvision 0.20.1 torchvision/datasets/cifar.py
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
    "batches.meta": "5ff9c542aee3614f3951f8cda6e48888",
}
SPLIT_SEED, VAL_PER_CLASS = 0, 500


def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arr_sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read_tar(tgz):
    out, members = {}, {}
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = os.path.basename(m.name)
            raw = tf.extractfile(m).read()
            members[name] = {"bytes": len(raw), "md5": hashlib.md5(raw).hexdigest(), "path_in_tar": m.name}
            if name in MEMBER_MD5:
                out[name] = pickle.load(io.BytesIO(raw), encoding="latin1")  # resmî CIFAR pickle (torchvision ile aynı)
    return out, members


def to_nhwc(entries):
    data = np.vstack([e["data"] for e in entries]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.concatenate([np.asarray(e["labels"] if "labels" in e else e["fine_labels"]) for e in entries])
    return np.ascontiguousarray(data, dtype=np.uint8), labels.astype(np.int64)


def write_or_compare_pt(path, images, labels, classes):
    ref = {"images": torch.tensor(images), "labels": torch.tensor(labels), "classes": list(classes)}
    if os.path.exists(path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        res = {
            "durum": "mevcuttu (K1 duman testi / torchvision) -> karşılaştırıldı",
            "images_equal": bool(d["images"].dtype == torch.uint8 and d["images"].shape == ref["images"].shape
                                  and torch.equal(d["images"], ref["images"])),
            "labels_equal": bool(d["labels"].dtype == torch.int64 and torch.equal(d["labels"], ref["labels"])),
            "classes_equal": list(d["classes"]) == ref["classes"],
            "dtype_images": str(d["images"].dtype), "dtype_labels": str(d["labels"].dtype),
            "shape_images": list(d["images"].shape),
        }
    else:
        tmp = path + ".tmp"
        torch.save(ref, tmp)
        os.replace(tmp, path)
        res = {"durum": "tar'dan üretildi (bu betik)"}
    res.update({"bytes": os.path.getsize(path), "sha256_file": file_hash(path, "sha256")})
    return res


def class_counts(labels, n=10):
    return np.bincount(labels, minlength=n).astype(int).tolist()


def row_hashes(images):
    return [hashlib.sha1(images[i].tobytes()).digest() for i in range(len(images))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    args = ap.parse_args()
    ws = os.path.abspath(args.ws)
    dd = os.path.join(ws, "data")
    cdir = os.path.join(dd, "cifar10")
    tgz = os.path.join(cdir, "cifar-10-python.tar.gz")
    M = {"tarih": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "betik": "scripts/veri_hazirla.py",
         "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__}}

    # 1. bütünlük
    size = os.path.getsize(tgz)
    md5 = file_hash(tgz, "md5")
    M["arsiv"] = {"url": URL, "dosya": "data/cifar10/cifar-10-python.tar.gz", "bytes": size, "bytes_resmi": TGZ_SIZE,
                  "md5": md5, "md5_resmi": TGZ_MD5, "md5_eslesme": md5 == TGZ_MD5,
                  "sha256": file_hash(tgz, "sha256")}
    if size != TGZ_SIZE or md5 != TGZ_MD5:
        print(json.dumps(M["arsiv"], indent=1))
        sys.exit("HATA: arşiv tamamlanmamış veya MD5 uyuşmuyor — dur.")
    ent, members = read_tar(tgz)
    for k, v in members.items():
        if k in MEMBER_MD5:
            v["md5_resmi"] = MEMBER_MD5[k]
            v["eslesme"] = v["md5"] == MEMBER_MD5[k]
    M["arsiv"]["uye_sayisi"] = len(members)
    M["arsiv"]["uye_toplam_bytes"] = int(sum(v["bytes"] for v in members.values()))
    M["arsiv"]["uyeler"] = members
    assert all(v.get("eslesme", True) for v in members.values()), "üye MD5 uyuşmazlığı"

    classes = list(ent["batches.meta"]["label_names"])
    tr_x, tr_y = to_nhwc([ent[f"data_batch_{i}"] for i in range(1, 6)])
    te_x, te_y = to_nhwc([ent["test_batch"]])
    del ent

    # 2. airbench biçimi .pt
    M["pt"] = {"train": write_or_compare_pt(os.path.join(cdir, "train.pt"), tr_x, tr_y, classes),
               "test": write_or_compare_pt(os.path.join(cdir, "test.pt"), te_x, te_y, classes)}
    M["pt"]["bicim"] = "{'images': uint8 NHWC (N,32,32,3), 'labels': int64 (N,), 'classes': list[str]} — airbench94_muon.py CifarLoader"
    M["siniflar"] = classes
    M["dizi_sha256"] = {"train_images": arr_sha256(tr_x), "train_labels": arr_sha256(tr_y),
                        "test_images": arr_sha256(te_x), "test_labels": arr_sha256(te_y)}

    # 3. split
    rng = np.random.Generator(np.random.PCG64(SPLIT_SEED))
    val_idx = []
    for c in range(10):
        idx = np.flatnonzero(tr_y == c)
        val_idx.append(rng.permutation(idx)[:VAL_PER_CLASS])
    val_idx = np.sort(np.concatenate(val_idx))
    train_idx = np.setdiff1d(np.arange(len(tr_y)), val_idx)  # sıralı
    assert len(train_idx) == 45000 and len(val_idx) == 5000 and len(np.intersect1d(train_idx, val_idx)) == 0
    sdir = os.path.join(dd, "splits"); os.makedirs(sdir, exist_ok=True)
    split = {"aciklama": "resmî CIFAR-10 train (50k, data/cifar10/train.pt sırası) -> 45k train + 5k val; "
                         "sınıf başına 500 val; numpy PCG64(seed=0), sınıf 0..9 sırasıyla permutation[:500]",
             "seed": SPLIT_SEED, "oran": "val = 5000/50000 = 0.10, sınıf-dengeli (500/sınıf)",
             "kaynak_train_labels_sha256": M["dizi_sha256"]["train_labels"],
             "kaynak_train_images_sha256": M["dizi_sha256"]["train_images"],
             "train_idx_sha256": arr_sha256(train_idx.astype(np.int64)),
             "val_idx_sha256": arr_sha256(val_idx.astype(np.int64)),
             "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
             "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist()}
    spath = os.path.join(sdir, "split_seed0.json")
    with open(spath, "w") as f:
        json.dump(split, f)
    ssha = file_hash(spath, "sha256")
    with open(spath + ".sha256", "w") as f:
        f.write(f"{ssha}  split_seed0.json\n")
    ytr, yva = tr_y[train_idx], tr_y[val_idx]
    M["split"] = {"dosya": "data/splits/split_seed0.json", "sha256_file": ssha,
                  "train_idx_sha256": split["train_idx_sha256"], "val_idx_sha256": split["val_idx_sha256"],
                  "seed": SPLIT_SEED, "n": {"train45k": len(ytr), "val5k": len(yva), "train50k_resmi": len(tr_y),
                                            "test10k_resmi": len(te_y)}}
    M["dagilim"] = {"train50k": class_counts(tr_y), "train45k": class_counts(ytr), "val5k": class_counts(yva),
                    "test10k": class_counts(te_y)}

    # 4. gürültü
    ndir = os.path.join(dd, "noisy"); os.makedirs(ndir, exist_ok=True)
    G_rows = {}
    for tip, oran in G.KOSULLAR:
        Texp = G.beklenen_matris(tip, oran)
        for s in G.SEEDLER:
            ntr, mtr = G.gurultu_uygula(ytr, tip, oran, s, "train")
            nva, mva = G.gurultu_uygula(yva, tip, oran, s, "val")
            # determinizm: ikinci çağrı birebir aynı
            ntr2, _ = G.gurultu_uygula(ytr, tip, oran, s, "train")
            assert np.array_equal(ntr, ntr2)
            name = f"{G.kosul_adi(tip, oran)}_s{s}"
            p = os.path.join(ndir, name + ".npz")
            np.savez(p, train_noisy=ntr, val_noisy=nva, mask=np.concatenate([mtr, mva]), train_mask=mtr, val_mask=mva,
                     split_sha256=np.array(ssha), kosul=np.array(name))
            Ttr, Ctr = G.gecis_matrisi(ytr, ntr)
            Tva, Cva = G.gecis_matrisi(yva, nva)
            per_cls_tr = (1 - np.diag(Ttr))
            G_rows[name] = {
                "tip": tip, "oran": oran, "seed": s, "npz_sha256": file_hash(p, "sha256"),
                "train_bozulan": int(mtr.sum()), "train_oran": float(mtr.mean()),
                "val_bozulan": int(mva.sum()), "val_oran": float(mva.mean()),
                "train_sinif_bozulma_min": float(per_cls_tr.min()), "train_sinif_bozulma_max": float(per_cls_tr.max()),
                "train_T_maxabs_sapma": float(np.abs(Ttr - Texp).max()),
                "val_T_maxabs_sapma": float(np.abs(Tva - Texp).max()),
                "train_T_sayim": Ctr.tolist(), "val_T_sayim": Cva.tolist(),
                "noisy_dagilim_train": class_counts(ntr), "noisy_dagilim_val": class_counts(nva),
            }
    # aynı koşulda farklı seed'ler farklı mı?
    for tip, oran in G.KOSULLAR:
        if oran == 0:
            continue
        a = np.load(os.path.join(ndir, f"{G.kosul_adi(tip, oran)}_s0.npz"))["train_mask"]
        b = np.load(os.path.join(ndir, f"{G.kosul_adi(tip, oran)}_s1.npz"))["train_mask"]
        G_rows[f"{G.kosul_adi(tip, oran)}_s0"]["s0_s1_mask_jaccard"] = float((a & b).sum() / (a | b).sum())
    M["gurultu"] = {"dizin": "data/noisy", "dosya_sayisi": len(G_rows), "kosullar": G_rows,
                    "konvansiyon": G.__doc__.strip()}

    # 5. sızıntı (tam bayt eşitliği, sha1 of 3072 bayt)
    h_tr = row_hashes(tr_x); h_te = row_hashes(te_x)
    h_t45 = [h_tr[i] for i in train_idx]; h_v5 = [h_tr[i] for i in val_idx]
    def cross(a, b):
        sb = set(b)
        return int(sum(1 for x in a if x in sb))
    def within(a):
        return int(len(a) - len(set(a)))
    M["sizinti"] = {
        "yontem": "sha1(uint8 HWC 3072 bayt) tam bayt eşitliği",
        "train50k_test_ortak_test_ornegi": cross(h_te, h_tr),
        "train45k_test_ortak_test_ornegi": cross(h_te, h_t45),
        "train45k_val_ortak_val_ornegi": cross(h_v5, h_t45),
        "val_test_ortak_test_ornegi": cross(h_te, h_v5),
        "train50k_ic_yinelenen": within(h_tr), "test_ic_yinelenen": within(h_te),
        "train50k_benzersiz": len(set(h_tr)), "test_benzersiz": len(set(h_te)),
    }

    with open(os.path.join(dd, "data_manifest.json"), "w") as f:
        json.dump(M, f, indent=1, ensure_ascii=False)

    # 6. stdout tabloları
    print("## arsiv", json.dumps({k: v for k, v in M["arsiv"].items() if k != "uyeler"}, ensure_ascii=False))
    for k, v in members.items():
        print(f"| {v['path_in_tar']} | {v['bytes']} | {v['md5']} | {v.get('eslesme', '-')} |")
    print("## pt", json.dumps(M["pt"], ensure_ascii=False))
    print("## split", json.dumps(M["split"], ensure_ascii=False))
    print("| sınıf | ad | train50k | train45k | val5k | test10k |")
    for c in range(10):
        print(f"| {c} | {classes[c]} | " + " | ".join(str(M['dagilim'][k][c]) for k in ["train50k", "train45k", "val5k", "test10k"]) + " |")
    print("| koşul | seed | train bozulan | train oran | val bozulan | val oran | sınıf-bozulma min–max (train) | max|T−T*| train | max|T−T*| val |")
    for name, r in G_rows.items():
        print(f"| {name.split('_s')[0]} | {r['seed']} | {r['train_bozulan']} | {r['train_oran']:.4f} | {r['val_bozulan']} | "
              f"{r['val_oran']:.4f} | {r['train_sinif_bozulma_min']:.4f}–{r['train_sinif_bozulma_max']:.4f} | "
              f"{r['train_T_maxabs_sapma']:.4f} | {r['val_T_maxabs_sapma']:.4f} |")
    print("## jaccard", {k: v.get("s0_s1_mask_jaccard") for k, v in G_rows.items() if "s0_s1_mask_jaccard" in v})
    print("## sizinti", json.dumps(M["sizinti"], ensure_ascii=False))


if __name__ == "__main__":
    main()
