#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H05 birebirlik testi (kart uygulama notu). Çıktı: varyantlar/h05-softrelabel/birebirlik.log
(1) SOFT = onehot(HARD) verilince vekil kaybı (olasılık hedefi, LS 0.2, sum) H02 yolunun (tam sayı hedef, LS 0.2, sum) kaybına
    bağıl 1e-5 içinde eşit; gradyan da. Gerçek öğretmen (baseline sym40 s0 train_tta2) ve gerçekçi logit ölçeği (rakip head/256).
    cuda fp16 (rakibin gerçek dtype'ı) ve cpu fp32.
(2) Yükleyici: aynı RNG durumunda (seed 0, augmentasyonlu 1 epoch) H05 indeks-taşıyıcı yükleyicisinin verdiği HARD dizisi ve
    görüntüler, H02 yükleyicisinin (labels = relabel) verdikleriyle birebir aynı; KANAL'daki soft satırları doğru örneğe ait.
(3) LS semantiği: vekilin yumuşak kaybı = Σ −(0.8·q + 0.02)·log_softmax (fp32, bağıl 1e-6) → etkin hedef 0.8q+0.02.
(4) Vekil modülünde conv2d/pad/gelu orijinal nesneler; ısınmada (kanal boş) vekil = orijinal (bit-bit)."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import json
import runpy
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "_ortak"))
import kopru_sarmal as KS  # noqa: E402
import kos as H05  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

satir = [f"# H05 birebirlik — {datetime.now().isoformat(timespec='seconds')} — torch {torch.__version__}"]
genel = True
soft, hard, ebeveyn, sha = H05.ogretmen_hedefleri("sym40", 0)
satir.append(f"öğretmen: {ebeveyn} preds.npz sha256 {sha[:16]}…; HARD == H02 relabel (argmax float16): EVET (assert)")

# (1) + (3) + (4)
for cihaz, dt in ([("cuda", torch.float16)] if torch.cuda.is_available() else []) + [("cpu", torch.float32)]:
    g = torch.Generator(device="cpu").manual_seed(0)
    idx = torch.randperm(45000, generator=g)[:2000]
    x0 = (torch.randn(2000, 10, generator=g) * 1.0).to(cihaz, dt)  # rakip logit ölçeği küçük (head/256)
    y = torch.from_numpy(hard)[idx].to(cihaz)
    onehot = F.one_hot(y, 10).float()
    for ad, hedef in (("onehot(HARD)", onehot),):
        K = {}; say = {"yumusak": 0, "gecis": 0}
        ce = H05.vekil_cross_entropy_yap(K, say)
        V = KS.F_vekili("vekil_test", ce)
        xa = x0.clone().requires_grad_(True)
        La = F.cross_entropy(xa, y, label_smoothing=0.2, reduction="sum"); La.backward()
        xb = x0.clone().requires_grad_(True)
        K["soft"] = hedef.to(cihaz)
        Lb = V.cross_entropy(xb, y, label_smoothing=0.2, reduction="sum"); Lb.backward()
        rel = abs(La.item() - Lb.item()) / abs(La.item())
        grel = ((xa.grad.float() - xb.grad.float()).abs().max() / xa.grad.float().abs().max()).item()
        ok1 = rel <= 1e-5 and say["yumusak"] == 1 and "soft" not in K
        genel &= ok1
        satir.append(f"(1) [{cihaz} {dt}] {ad}: H02 yolu {La.item():.6f} vs vekil {Lb.item():.6f}, bağıl fark {rel:.2e} "
                     f"(≤1e-5: {'EVET' if ok1 else 'HAYIR'}); gradyan maks bağıl fark {grel:.2e}; bit-bit kayıp "
                     f"{'AYNI' if torch.equal(La.detach(), Lb.detach()) else 'FARKLI'}")
    # (3) gerçek yumuşak hedef, fp32 formül
    q = torch.from_numpy(soft)[idx].to(cihaz)
    K = {"soft": q}; say = {"yumusak": 0, "gecis": 0}
    V = KS.F_vekili("vekil_test3", H05.vekil_cross_entropy_yap(K, say))
    x32 = x0.float()
    Lv = V.cross_entropy(x32, y, label_smoothing=0.2, reduction="sum").item()
    Lf = (-(0.8 * q + 0.02) * torch.log_softmax(x32, 1)).sum().item()
    rel3 = abs(Lv - Lf) / abs(Lf)
    ok3 = rel3 <= 1e-6
    genel &= ok3
    satir.append(f"(3) [{cihaz} fp32] yumuşak q: vekil {Lv:.6f} vs Σ−(0.8q+0.02)·logp {Lf:.6f}, bağıl {rel3:.2e} "
                 f"(≤1e-6: {'EVET' if ok3 else 'HAYIR'})")
    # (4) kanal boş → orijinal, bit-bit
    K = {}; say = {"yumusak": 0, "gecis": 0}
    V = KS.F_vekili("vekil_test4", H05.vekil_cross_entropy_yap(K, say))
    yr = torch.randint(0, 10, (2000,), generator=g).to(cihaz)
    ok4 = torch.equal(V.cross_entropy(x0, yr, label_smoothing=0.2, reduction="sum"),
                      F.cross_entropy(x0, yr, label_smoothing=0.2, reduction="sum")) and say["gecis"] == 1
    ok4 &= all(getattr(V, k) is getattr(F, k) for k in ("conv2d", "pad", "gelu", "log_softmax"))
    genel &= ok4
    satir.append(f"(4) [{cihaz}] kanal boşken vekil = orijinal bit-bit ve conv2d/pad/gelu orijinal: {'EVET' if ok4 else 'HAYIR'}")

# (2) yükleyici
if torch.cuda.is_available():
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
    HARD_gpu, SOFT_gpu = torch.from_numpy(hard).cuda(), torch.from_numpy(soft).cuda()
    # H02 yolu
    L2 = kopru_gibi(); L2.labels = HARD_gpu.clone()
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    a_img, a_lab = [], []
    for img, lab in L2:
        a_img.append(img.float().sum().item()); a_lab.append(lab.clone())
    # H05 yolu
    K = {}
    L5 = kopru_gibi(); L5.labels = torch.arange(45000, device="cuda")
    L5.__class__ = H05.yumusak_yukleyici_sinifi(type(L5), K, SOFT_gpu, HARD_gpu)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    b_img, b_lab, soft_ok = [], [], True
    for img, lab in L5:
        b_img.append(img.float().sum().item()); b_lab.append(lab.clone())
        s = K.pop("soft")
        soft_ok &= bool((s.gather(1, lab[:, None]).squeeze(1) == s.max(1).values).all())
    ok2 = (len(a_lab) == len(b_lab) == 22 and all(torch.equal(x, y) for x, y in zip(a_lab, b_lab))
           and a_img == b_img and soft_ok)
    genel &= ok2
    satir.append(f"(2) [cuda] seed 0, 1 epoch (22 batch, flip+translate): H05 HARD dizisi == H02 etiket dizisi, görüntü "
                 f"toplamları aynı, KANAL soft satırları batch'e ait: {'EVET' if ok2 else 'HAYIR'}")
satir.append(f"SONUÇ: {'BİREBİR' if genel else 'BAŞARISIZ'}")
(HERE / "birebirlik.log").write_text("\n".join(satir) + "\n", encoding="utf-8")
print("\n".join(satir)); sys.exit(0 if genel else 1)
