#!/usr/bin/env python
"""N01 (hipotezler/N01.md): CIFAR-10N insan etiketlerini güvenli biçimde okuyup c10n-{worst,aggre}_s{0..4}.npz üretir.
Güvenlik: pickle yalnız torch.load(weights_only=True) ile bir kez okunur, hemen .npy'ye çevrilir (allow_pickle=False ile
yeniden okunur). Hizalama kapısı: clean_label == bizim CIFAR-10 eğitim etiketlerimiz (50000/50000), aksi hâlde dur.
Kullanım: python -I scripts/veri_ekle_n01.py <WS>   (manifest'e yalnız ekleme: gurultu.kosullar[c10n-*] + gurultu.ek_n01)"""
import hashlib, json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

WS = Path(sys.argv[1]).resolve(); D = WS / "data"
HAM = D / "cifar10n_ham" / "CIFAR-10_human.pt"
BEK_BLOB = "e5466d3cdb2fe3bade64c4ab58f20e18de15f217"  # GitHub API, UCSC-REAL/cifar-10-100n main data/CIFAR-10_human.pt
def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
b = HAM.read_bytes()
assert hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == BEK_BLOB, "git blob sha uyuşmuyor"
# Pickle opcode taraması (pickletools, çalıştırmadan): GLOBAL'ler yalnız numpy _reconstruct/ndarray/dtype ve _codecs.encode;
# BINPERSID yok (torch depolaması yok, diziler satır içi). torch.load(weights_only=True) numpy 2'deki modül adı farkı yüzünden
# bu globalleri tanımadığından, yalnız bu dört adı çözen kısıtlı bir Unpickler kullanılır (başka her global reddedilir).
import io, pickle, zipfile, _codecs
_IZIN = {("numpy.core.multiarray", "_reconstruct"): np.zeros(1).__reduce__()[0],
         ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype, ("_codecs", "encode"): _codecs.encode}
class Kisitli(pickle.Unpickler):
    def find_class(self, mod, ad):
        if (mod, ad) in _IZIN: return _IZIN[(mod, ad)]
        raise pickle.UnpicklingError(f"izin verilmeyen global: {mod}.{ad}")
    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent_load beklenmiyordu")
with zipfile.ZipFile(HAM) as zf:
    assert sorted(zf.namelist()) == ["archive/data.pkl", "archive/version"], zf.namelist()
    ham = Kisitli(io.BytesIO(zf.read("archive/data.pkl"))).load()
print("anahtarlar:", {k: (type(v).__name__, getattr(v, "shape", None)) for k, v in ham.items()})
L = {k: np.asarray(v).astype(np.int64) for k, v in ham.items()}
del ham
npy = D / "cifar10n_ham" / "cifar10n_etiketler.npz"
np.savez(npy, **L)
with np.load(npy, allow_pickle=False) as z: L = {k: z[k] for k in z.files}
temiz50k = torch.load(D / "cifar10" / "train.pt", map_location="cpu", weights_only=True)["labels"].numpy().astype(np.int64)
assert L["clean_label"].shape == (50000,) and (L["clean_label"] == temiz50k).all(), \
    f"HİZALAMA KAPISI: {(L['clean_label'] != temiz50k).sum()} uyumsuz"
print("hizalama kapısı: 50000/50000 eşleşme")
split_yol = D / "splits" / "split_seed0.json"; split = json.loads(split_yol.read_text())
tr, va = np.asarray(split["train_idx"]), np.asarray(split["val_idx"]); split_sha = sha256(split_yol)
man_yol = D / "data_manifest.json"; man = json.loads(man_yol.read_text(encoding="utf-8"))
eklenen = []
for kos, anahtar in (("c10n-worst", "worse_label"), ("c10n-aggre", "aggre_label")):
    y = L[anahtar]; m = y != temiz50k
    for s in range(5):  # etiketler tohumdan bağımsız; dosyalar s0–s4 için özdeş
        p = D / "noisy" / f"{kos}_s{s}.npz"
        assert not p.exists(), p
        np.savez(p, train_noisy=y[tr], val_noisy=y[va], mask=m, train_mask=m[tr], val_mask=m[va],
                 split_sha256=np.array(split_sha))
        man["gurultu"]["kosullar"][f"{kos}_s{s}"] = {
            "tip": "cifar10n", "anahtar": anahtar, "seed": s, "npz_sha256": sha256(p),
            "train_bozulan": int(m[tr].sum()), "train_oran": round(float(m[tr].mean()), 6),
            "val_bozulan": int(m[va].sum()), "val_oran": round(float(m[va].mean()), 6),
            "tum50k_oran": round(float(m.mean()), 6)}
        eklenen.append(f"{kos}_s{s}")
    print(kos, "train45k oran", round(float(m[tr].mean()) * 100, 2), "val5k", round(float(m[va].mean()) * 100, 2),
          "50k", round(float(m.mean()) * 100, 2))
man["gurultu"]["ek_n01"] = {"tarih": datetime.now().astimezone().isoformat(timespec="seconds"),
    "betik": "scripts/veri_ekle_n01.py", "kaynak": "https://github.com/UCSC-REAL/cifar-10-100n data/CIFAR-10_human.pt",
    "ham_sha256": sha256(HAM), "git_blob_sha1": BEK_BLOB, "eklenen": eklenen,
    "not": "Yalnız ekleme. Hizalama: clean_label == train.pt etiketleri 50000/50000. Etiketler tohumdan bağımsız."}
tmp = man_yol.with_suffix(".json.tmp"); tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
tmp.replace(man_yol); print("manifest güncellendi:", len(eklenen), "kayıt")
