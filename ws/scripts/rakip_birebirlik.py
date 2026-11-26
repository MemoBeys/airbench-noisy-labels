#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rakip_birebirlik.py — rakip_kos.py'nin sarmaladığı parçaların rakiple birebir olduğunun kanıtı.
  (1) Alt-küme yükleyici: idx = arange(50000) ile kurulan yükleyici, ORİJİNAL CifarLoader("cifar10", train=True) ile
      images/labels/len/bellek düzeni açısından bit-bit aynı; train45k alt kümesi = orijinal images[train_idx].
  (2) Değerlendirme sarmalayıcısı: aynı model + loader üzerinde orijinal evaluate ile aynı değeri döndürür.
  (3) Augmentasyon yolu: aynı RNG durumundan, orijinal ve alt-küme (tam idx) yükleyicinin ilk epoch batch'leri aynı.
Kullanım: python scripts/rakip_birebirlik.py   (cwd önemsiz)  → çıktı rakip/birebirlik.log'a tee edilir.
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import json, runpy, sys
from pathlib import Path
import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
DATA = WS / "data"
os.chdir(DATA)
g = runpy.run_path(str(WS / "rakip/airbench/airbench94_muon.py"), run_name="birebirlik")
G = g["main"].__globals__
Orig = G["CifarLoader"]
split = json.loads((DATA / "splits/split_seed0.json").read_text())
tr_idx = torch.tensor(split["train_idx"], device="cuda")


def alt_kume(idx, etiket, egitim, bs, aug):  # rakip_kos.py ile aynı gövde
    L = Orig(str(DATA / "cifar10"), train=True, batch_size=bs, aug=aug)
    L.images = L.images[idx].contiguous(memory_format=torch.channels_last)
    L.labels = etiket.clone()
    L.drop_last = egitim; L.shuffle = egitim
    return L


aug = dict(flip=True, translate=2)
A = Orig("cifar10", train=True, batch_size=2000, aug=aug)
B = alt_kume(torch.arange(50000, device="cuda"), A.labels, True, 2000, aug)
ok1 = torch.equal(A.images, B.images) and torch.equal(A.labels, B.labels) and len(A) == len(B) \
    and A.images.stride() == B.images.stride() and A.drop_last == B.drop_last and A.shuffle == B.shuffle
print(f"(1a) tam idx alt-küme == orijinal (images, labels, len={len(A)}, stride, drop_last/shuffle): {ok1}")
C = alt_kume(tr_idx, A.labels[tr_idx], True, 2000, aug)
ok1b = torch.equal(C.images, A.images[tr_idx]) and len(C) == 45000 // 2000 and C.images.is_contiguous(memory_format=torch.channels_last)
print(f"(1b) train45k alt-küme == orijinal images[train_idx], len={len(C)} (=22 adım/epoch), channels_last: {ok1b}")
val_set = set(split["val_idx"])
ok1c = torch.equal(C.normalize(C.images[:5000]), A.normalize(A.images[tr_idx[:5000]])) \
    and not (set(tr_idx[:5000].tolist()) & val_set)
print(f"(1c) whitening girdisi = ilk 5000 TRAIN45K görüntüsü (val5k'dan değil): {ok1c}; "
      f"ilk 5000'in en büyük 50k indeksi {int(tr_idx[4999])}")

torch.manual_seed(123); a_b = [x.clone() for x, _ in A]
torch.manual_seed(123); b_b = [x.clone() for x, _ in B]
ok3 = all(torch.equal(x, y) for x, y in zip(a_b, b_b)) and len(a_b) == len(b_b)
print(f"(3) aynı RNG ile augmentasyonlu ilk epoch batch'leri aynı ({len(a_b)} batch): {ok3}")
n_b = len(a_b)
del a_b, b_b, B, C
A.proc_images = {}
torch.cuda.empty_cache()

model = G["CifarNet"]().cuda().to(memory_format=torch.channels_last)
model.reset()
model.init_whiten(A.normalize(A.images[:5000]))
V = alt_kume(torch.arange(5000, device="cuda"), A.labels[:5000], False, 2000, None)
orig_eval = G["evaluate"](model, V, 0)
logits = G["infer"](model, V, 0)
wrapped = (logits.argmax(1) == V.labels).float().mean().item()
print(f"(2) evaluate: orijinal={orig_eval:.6f} sarmalayıcı ifadesi={wrapped:.6f} eşit: {orig_eval == wrapped}")
tum = ok1 and ok1b and ok1c and ok3 and orig_eval == wrapped
print("SONUÇ:", "BİREBİR" if tum else "FARK VAR")
sys.exit(0 if tum else 1)
