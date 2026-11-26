#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H04 birebirlik/duman denetimleri (kart uygulama notu). Çıktı: varyantlar/h04-cleanlab/birebirlik.log
(i)  Bayrak maskesi tümüyle False → son eğitim yükleyicisi (kos.indirge, KEEP = 0..44999) köprü yükleyicisiyle bit-bit aynı:
     45k görüntü/etiket, len(loader) 22, rakip formülüyle 176 adım (ebeveyn adim_sayisi 176); aynı RNG'de 1 epoch'un batch'leri aynı.
(ii) Kat k'nın eğitim ve tutulan indeksleri kesişmez, birleşimleri 45k; tabakalama (sınıf başına tutulan sayısı); aynı seed → aynı
     katlar, farklı seed → farklı katlar. sym40 ve sym0, seed 0–4.
(iii) Kat modelinin ilk batch logitleri bir öncekinden farklı (reset çalışıyor): koşum içinde ölçülür (metrics kat_reset_ok,
     kosum_bilgi reset_parmak_izi); duman sonucu bu dosyaya --ekle-kosum ile eklenir.
(iv) Gözlem vekili (F proxy) kaybı orijinal F.cross_entropy ile bit-bit aynı (kayıp + gradyan, cuda fp16)."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import json
import runpy
import sys
from datetime import datetime
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "_ortak"))
import kopru_sarmal as KS  # noqa: E402
import kos as H04  # noqa: E402
import numpy as np  # noqa: E402

ap = __import__("argparse").ArgumentParser()
ap.add_argument("--ekle-kosum", default=None, help="duman run dizini: (iii) sonucunu log'a ekle")
a = ap.parse_args()
LOG = HERE / "birebirlik.log"

if a.ekle_kosum:
    rd = Path(a.ekle_kosum)
    m = json.loads((rd / "metrics.json").read_text()); b = json.loads((rd / "kosum_bilgi.json").read_text())
    s = (f"(iii) [{rd.name}] kat_reset_ok={m['kat_reset_ok']} · ilk-batch logitleri ardışık katlarda farklı: "
         f"{b['kat_ilk_batch_logit_farkli']} · reset sonrası |W_head| parmak izi {[round(x, 3) for x in b['reset_parmak_izi']]} vs "
         f"önceki kat sonu {[round(x, 3) for x in b['kat_son_parmak_izi']]} · adim_sayisi {m['adim_sayisi']} = 8·floor({m['n_kalan']}/2000) "
         f"= {m['beklenen_adim_sayisi']} · degisiklik_devrede {m['degisiklik_devrede']} → {'GEÇTİ' if m['kat_reset_ok'] == 1 else 'BAŞARISIZ'}")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")
    print(s); sys.exit(0 if m["kat_reset_ok"] == 1 else 1)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

satir = [f"# H04 birebirlik — {datetime.now().isoformat(timespec='seconds')} — torch {torch.__version__}"]
genel = True

# (ii) katlar
for kosul in ("sym40", "sym0"):
    for s in range(5):
        y = KS.egitim_etiketleri(kosul, s)
        k1, k2 = H04.kat_atamasi(y, s), H04.kat_atamasi(y, s)
        ok = np.array_equal(k1, k2) and (k1 >= 0).all()
        for k in range(4):
            tr, te = np.flatnonzero(k1 != k), np.flatnonzero(k1 == k)
            ok &= len(np.intersect1d(tr, te)) == 0 and len(np.union1d(tr, te)) == 45000 and len(te) == 11250
            cnt = np.bincount(y[te], minlength=10)
            ok &= (np.abs(cnt - np.bincount(y, minlength=10) / 4) <= 1).all()
        if s > 0:
            ok &= not np.array_equal(k1, H04.kat_atamasi(y, 0))
        genel &= ok
        if s == 0 or not ok:
            satir.append(f"(ii) {kosul} s{s}: 4 kat × 11250, eğitim∩tutulan=∅, birleşim=45k, tabakalı (±1/sınıf), deterministik"
                         f"{', s0 katlarından farklı' if s else ''}: {'EVET' if ok else 'HAYIR'}")
satir.append(f"(ii) sym40/sym0 × s0–4 (10 bölme) hepsi: {'EVET' if genel else 'HAYIR'}")

# (i) boş bayrak → son yükleyici = köprü yükleyicisi
g = runpy.run_path(str(KS.WS / "rakip" / "airbench" / "airbench94_muon.py"), run_name="rakip_test")
Orig = g["CifarLoader"]
split = json.loads((KS.DATA / "splits" / "split_seed0.json").read_text())
TR = torch.tensor(split["train_idx"]).cuda()
noisy = torch.from_numpy(KS.egitim_etiketleri("sym40", 0)).cuda()


def kopru_gibi():
    L = Orig(str(KS.DATA / "cifar10"), train=True, batch_size=2000, aug=dict(flip=True, translate=2))
    L.images = L.images[TR].contiguous(memory_format=torch.channels_last)
    L.labels = noisy.clone(); L.drop_last = True; L.shuffle = True
    return L


bayrak = np.zeros(45000, dtype=bool)
KEEP = torch.from_numpy(np.flatnonzero(~bayrak)).cuda()
A = kopru_gibi(); B = H04.indirge(kopru_gibi(), KEEP)
ok1 = (torch.equal(A.images, B.images) and torch.equal(A.labels, B.labels) and len(A) == len(B) == 22
       and ceil(8 * len(B)) == 176 and B.images.is_contiguous(memory_format=torch.channels_last)
       and A.images.stride() == B.images.stride())
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
ba = [(x.clone(), y.clone()) for x, y in A]
torch.manual_seed(0); torch.cuda.manual_seed_all(0)
bb = [(x.clone(), y.clone()) for x, y in B]
ok1 &= len(ba) == len(bb) == 22 and all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(ba, bb))
del ba, bb
genel &= ok1
satir.append(f"(i) bayrak tümü False: son yükleyici köprü yükleyicisiyle bit-bit aynı (görüntü, etiket, stride), len 22, "
             f"adım ceil(8·22)=176 (ebeveyn 176), aynı RNG'de 22 batch aynı: {'EVET' if ok1 else 'HAYIR'}")
# kat alt kümesi: 33750 → len 16 → 128 adım; indirge iterasyondan sonra çağrılırsa reddeder
kat = H04.kat_atamasi(KS.egitim_etiketleri("sym40", 0), 0)
C = H04.indirge(kopru_gibi(), torch.from_numpy(np.flatnonzero(kat != 0)).cuda())
ok1b = len(C.images) == 33750 and len(C) == 16 and torch.equal(C.labels.cpu(), torch.from_numpy(KS.egitim_etiketleri("sym40", 0)[kat != 0]))
try:
    next(iter(C)); H04.indirge(C, KEEP); ok1b = False
except AssertionError:
    pass
genel &= ok1b
satir.append(f"(i-b) kat0 eğitim alt kümesi 33750 örnek, len 16 (128 adım), etiketler train_noisy[kat≠0]; iterasyon sonrası "
             f"indirgeme reddediliyor: {'EVET' if ok1b else 'HAYIR'}")
del A, B, C
torch.cuda.empty_cache()

# (iv) gözlem vekili bit-bit
gx = torch.Generator(device="cpu").manual_seed(0)
x0 = torch.randn(2000, 10, generator=gx).cuda().half(); yy = torch.randint(0, 10, (2000,), generator=gx).cuda()
D = {"yakala": False}
V = KS.F_vekili("t", lambda *a_, **k_: F.cross_entropy(*a_, **k_))
xa = x0.clone().requires_grad_(True); La = F.cross_entropy(xa, yy, label_smoothing=0.2, reduction="sum"); La.backward()
xb = x0.clone().requires_grad_(True); Lb = V.cross_entropy(xb, yy, label_smoothing=0.2, reduction="sum"); Lb.backward()
ok4 = torch.equal(La, Lb) and torch.equal(xa.grad, xb.grad) and all(getattr(V, k) is getattr(F, k) for k in ("conv2d", "pad", "gelu"))
genel &= ok4
satir.append(f"(iv) F vekili (geçirgen) kayıp+gradyan bit-bit aynı, conv2d/pad/gelu orijinal: {'EVET' if ok4 else 'HAYIR'}")

# cleanlab imza
import inspect  # noqa: E402
from cleanlab.filter import find_label_issues  # noqa: E402
sig = {n: p.default for n, p in inspect.signature(find_label_issues).parameters.items()}
ok5 = all(sig.get(n, object()) == v for n, v in H04.CL_KART.items())
genel &= ok5
satir.append(f"(v) cleanlab 2.9.0 find_label_issues varsayılanları kart ayarlarıyla aynı ({', '.join(H04.CL_KART)}): "
             f"{'EVET' if ok5 else 'HAYIR'}; kartta listelenen low_memory=False 2.9.0 imzasında YOK (etkisiz, kayıt)")
satir.append(f"SONUÇ (i, ii, iv, v): {'BİREBİR' if genel else 'BAŞARISIZ'} — (iii) koşum içinde ölçülür, duman sonrası aşağıya eklenir")
LOG.write_text("\n".join(satir) + "\n", encoding="utf-8")
print("\n".join(satir)); sys.exit(0 if genel else 1)
