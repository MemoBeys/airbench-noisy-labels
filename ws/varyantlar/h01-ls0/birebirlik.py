#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H01 birebirlik testi (kart uygulama notu): vekil label_smoothing=0.2 ile kurulursa çıktı ve gradyan, orijinal
F.cross_entropy ile BİT-BİT aynı olmalı. Tek batch (2000×10, fp16 logit — rakibin head çıktısı fp16), GPU ve CPU.
Ek: LS=0 vekili F.cross_entropy(label_smoothing=0.0) ile bit-bit aynı ve LS=0.2'den farklı.
Çıktı: varyantlar/h01-ls0/birebirlik.log"""
import sys
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "_ortak"))
import kopru_sarmal as KS  # noqa
import kos as H01  # noqa
import torch
import torch.nn.functional as F

satir = [f"# H01 birebirlik — {datetime.now().isoformat(timespec='seconds')} — torch {torch.__version__}"]
genel = True
for cihaz in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
    g = torch.Generator(device="cpu").manual_seed(0)
    dt = torch.float16 if cihaz == "cuda" else torch.float32  # CPU'da fp16 log_softmax desteği sınırlı
    # logit ölçeği 1: rakibin head çıktısı küçüktür (head/256); ölçek 3'te fp16 'sum' LS-CE taşar (inf), test anlamsızlaşır
    x0 = (torch.randn(2000, 10, generator=g) * 1).to(cihaz, dt)
    y = torch.randint(0, 10, (2000,), generator=g).to(cihaz)
    def kayip_grad(fn):
        x = x0.clone().requires_grad_(True)
        L = fn(x, y, label_smoothing=0.2, reduction="sum"); L.backward()
        return L.detach(), x.grad.detach()
    L0, g0 = kayip_grad(F.cross_entropy)
    V02 = KS.F_vekili("vekil_test_02", H01.vekil_cross_entropy_yap(0.2))
    L1, g1 = kayip_grad(V02.cross_entropy)
    ok1 = torch.equal(L0, L1) and torch.equal(g0, g1)
    V00 = KS.F_vekili("vekil_test_00", H01.vekil_cross_entropy_yap(0.0))
    L2, g2 = kayip_grad(V00.cross_entropy)
    x = x0.clone().requires_grad_(True); L3 = F.cross_entropy(x, y, label_smoothing=0.0, reduction="sum"); L3.backward()
    ok2 = torch.equal(L2, L3.detach()) and torch.equal(g2, x.grad)
    ok3 = not torch.equal(L2, L0)
    ok4 = all(getattr(V02, k) is getattr(F, k) for k in ("conv2d", "pad", "gelu", "one_hot", "log_softmax"))
    genel &= ok1 and ok2 and ok3 and ok4
    satir += [f"[{cihaz} {dt}] vekil(ls=0.2) == F.cross_entropy(ls=0.2): kayıp+gradyan bit-bit {'AYNI' if ok1 else 'FARKLI'} "
              f"(kayıp {L0.item():.6f} / {L1.item():.6f})",
              f"[{cihaz} {dt}] vekil(ls=0.0) == F.cross_entropy(ls=0.0): bit-bit {'AYNI' if ok2 else 'FARKLI'} (kayıp {L2.item():.6f})",
              f"[{cihaz} {dt}] vekil(ls=0.0) != ls=0.2 (değişiklik etkili): {'EVET' if ok3 else 'HAYIR'}",
              f"[{cihaz}] vekil modülünde conv2d/pad/gelu/one_hot/log_softmax orijinal nesneler: {'EVET' if ok4 else 'HAYIR'}"]
satir.append(f"SONUÇ: {'BİREBİR' if genel else 'BAŞARISIZ'}")
(HERE / "birebirlik.log").write_text("\n".join(satir) + "\n", encoding="utf-8")
print("\n".join(satir)); sys.exit(0 if genel else 1)
