#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H03 birebirlik testi (kart uygulama notu): T̂ = I verildiğinde vekil, orijinal LS-CE (ls=0.2, sum) ile
sayısal toleransta (≤1e-5 göreli) aynı kaybı vermeli. Aynı fp32 logit üzerinde kayıp ve gradyan karşılaştırılır.
Bilgi amaçlı: rakibin gerçek yolu fp16 logit üzerinde F.cross_entropy'dir; vekil hesabı fp32'de yapar (kart:
softmax(outputs.float())) — fp16 yol ile fark ayrıca raporlanır (sınama değil).
Ek: T̂ tahmincisi oyuncak örnekte (bilinen T ile üretilmiş, çapalar mevcut) T'yi geri buluyor mu.
Çıktı: varyantlar/h03-fwdT/birebirlik.log"""
import sys
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "_ortak"))
import kopru_sarmal as KS  # noqa
import kos as H03  # noqa
import numpy as np
import torch
import torch.nn.functional as F

satir = [f"# H03 birebirlik — {datetime.now().isoformat(timespec='seconds')} — torch {torch.__version__}"]
genel = True
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
g = torch.Generator(device="cpu").manual_seed(0)
def karsilastir(ad, x0, y, sinav):
    global genel
    V = KS.F_vekili("vekil_test_I", H03.vekil_cross_entropy_yap(np.eye(10)))
    xa = x0.clone().requires_grad_(True); La = F.cross_entropy(xa, y, label_smoothing=0.2, reduction="sum"); La.backward()
    xb = x0.clone().requires_grad_(True); Lb = V.cross_entropy(xb, y, label_smoothing=0.2, reduction="sum"); Lb.backward()
    rel = abs(La.item() - Lb.item()) / abs(La.item())
    grel = ((xa.grad - xb.grad).norm() / xa.grad.norm()).item()
    pmin = torch.softmax(x0, 1).min().item()
    ok = rel <= 1e-5
    if sinav:
        genel &= ok
    xh = x0.half().clone().requires_grad_(True); Lh = F.cross_entropy(xh, y, label_smoothing=0.2, reduction="sum")
    relh = abs(Lh.float().item() - Lb.item()) / abs(Lb.item())
    etiket = ("GEÇTİ" if ok else "KALDI") if sinav else ("bilgi: clamp 1e-7 devrede" if not ok else "bilgi")
    satir.append(f"[{cihaz} fp32, {ad}] T=I: orijinal {La.item():.6f} vekil {Lb.item():.6f} göreli fark {rel:.2e} "
                 f"(≤1e-5: {etiket}); gradyan göreli fark {grel:.2e}; min p {pmin:.1e}; "
                 f"[bilgi] fp16 orijinal yol ile göreli fark {relh:.2e}")

# (a) SINAV: gerçekçi logit — ebeveyn koşumlarının train45k TTA'sız olasılıklarının log'u (ilk 2000 örnek; yalnız test
#     girdisi olarak; min p ≈ 1e-3, clamp 1e-7 devreye girmez). Etiket: aynı satırların train_noisy'si.
for kosul in ("sym0", "asym40"):
    P, _, _ = KS.ebeveyn_preds_anahtari(kosul, 0, "train_notta")
    x0 = torch.tensor(np.log(P[:2000].astype(np.float64)), dtype=torch.float32, device=cihaz)
    y = torch.from_numpy(KS.egitim_etiketleri(kosul, 0)[:2000]).to(cihaz)
    karsilastir(f"gerçekçi logit (baseline-{kosul} s0)", x0, y, True)
# (b) SINAV: sentetik N(0,1) logit
x0 = torch.randn(2000, 10, generator=g).to(cihaz); y = torch.randint(0, 10, (2000,), generator=g).to(cihaz)
karsilastir("sentetik ölçek 1", x0, y, True)
# (c) BİLGİ: aşırı logit (p < 1e-7 olan sınıflar) — fark kartın belirttiği clamp_min(1e-7)'den gelir, beklenir
for olcek in (3.0, 6.0):
    x0 = (torch.randn(2000, 10, generator=g) * olcek).to(cihaz); y = torch.randint(0, 10, (2000,), generator=g).to(cihaz)
    karsilastir(f"sentetik ölçek {olcek} (aşırı)", x0, y, False)
# T̂ tahmincisi oyuncak doğrulama: temiz posterior keskin olan örneklerden gürültülü posterior = p_temiz @ T
rng = np.random.default_rng(0)
T = np.full((10, 10), 0.0); np.fill_diagonal(T, 0.6)
for s, t in [(9, 1), (2, 0), (4, 7), (3, 5), (5, 3)]:
    T[s, t] = 0.4
for i in range(10):
    if T[i].sum() < 1: T[i, i] = 1.0
lg = rng.normal(size=(45000, 10)) * 2; lg[np.arange(45000), rng.integers(0, 10, 45000)] += rng.uniform(0, 12, 45000)
pc = np.exp(lg - lg.max(1, keepdims=True)); pc /= pc.sum(1, keepdims=True)
That, _ = H03.T_hat_tahmin(pc @ T)
hata = np.abs(That - T).max()
ok_t = hata < 0.05
genel &= ok_t
satir.append(f"[T̂ tahmincisi, oyuncak] bilinen T (asym40 benzeri) geri bulma max|T̂-T| = {hata:.4f} (<0.05: {'GEÇTİ' if ok_t else 'KALDI'}); "
             f"satır toplamları {That.sum(1).min():.6f}…{That.sum(1).max():.6f}")
satir.append(f"SONUÇ: {'BİREBİR (tolerans içinde)' if genel else 'BAŞARISIZ'}")
(HERE / "birebirlik.log").write_text("\n".join(satir) + "\n", encoding="utf-8")
print("\n".join(satir)); sys.exit(0 if genel else 1)
