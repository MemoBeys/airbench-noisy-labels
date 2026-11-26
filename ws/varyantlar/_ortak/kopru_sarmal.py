#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kopru_sarmal.py — tur 1 varyantlarının (H01/H02/H03) ORTAK sarmalayıcısı.

scripts/rakip_kos.py ve rakip/airbench DEĞİŞTİRİLMEZ. Köprü modül olarak yüklenir (importlib) ve
yalnız modül-yerel `runpy` adı bir ince kabukla değiştirilir: kabuk orijinal runpy.run_path'i çağırır,
rakibin GERÇEK global ad alanını (G) alır ve varyantın iki kancasını uygular:
  * rakip_kancasi(G)            : örn. G["F"] → torch.nn.functional vekili (H01, H03).
  * main_kancasi(orig_main, G)  : G["main"] sarmalanır (H02: yalnız gerçek koşumun train yükleyicisinin
                                  etiketi değiştirilir). Köprü G'yi g["main"].__globals__ ile aldığı için
                                  (g = run_path'in döndürdüğü KOPYA, orijinal main) G'nin kendisi değişmez.
Sonra köprünün main()'i aynı argümanlarla (--mod gurultu --kosul K --seed S --run-dir RD) çalışır:
eğitim, değerlendirici (temiz etiket/maske YALNIZ orada), metrics.json/preds.npz/egri.json aynen köprüden.

Köprü bittikten sonra son_islem(rd, ek) — DEĞERLENDİRİCİ tarafı (eğitim bitmiş, model yok):
  ortak ek metrikler: ece_val_tta2 ve val_kacak_* (scripts/hata_analizi.py tanımlarıyla birebir),
  surec_duvar_sn, ebeveyn_run_id, degisiklik_devrede (kancanın gerçekten devreye girdiğinin sayısal kanıtı).
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # torch import'undan ÖNCE (env/KURULUM.md)

import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
KOPRU = WS / "scripts" / "rakip_kos.py"
HATA_ANALIZI = WS / "scripts" / "hata_analizi.py"
DATA = WS / "data"
KOSULLAR = ["sym0", "sym20", "sym40", "asym20", "asym40", "c10n-worst", "c10n-aggre"]  # tur 1 kartlarının koşulları; N01 (2026-11-26): c10n-* yalnız ekleme


def _modul_yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def atomik_json(yol: Path, veri):
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def ebeveyn_dizini(kosul: str, seed: int) -> Path:
    """Ebeveyn = aynı (koşul, seed) baseline koşumu. Tam olarak bir eşleşme şart (kart uygulama notu)."""
    c = sorted((WS / "runs").glob(f"*_baseline-{kosul}_s{seed}"))
    assert len(c) == 1, f"ebeveyn çözülemedi: runs/*_baseline-{kosul}_s{seed} → {len(c)} eşleşme"
    return c[0]


def ebeveyn_preds_anahtari(kosul: str, seed: int, anahtar: str):
    """Ebeveyn dizininden YALNIZ preds.npz[anahtar] okunur (npz üyesi tembel açılır; diğer anahtarlar okunmaz).
    metrics.json, egri.json, .done, val_* ve gürültü npz'sindeki temiz etiket/maske OKUNMAZ."""
    d = ebeveyn_dizini(kosul, seed)
    yol = d / "preds.npz"
    with np.load(yol) as z:
        P = np.asarray(z[anahtar])
    return P, d.name, sha256(yol)


def egitim_etiketleri(kosul: str, seed: int):
    """Yöntem tarafının görebildiği etiketler: YALNIZ train_noisy (ve val_noisy)."""
    with np.load(DATA / "noisy" / f"{kosul}_s{seed}.npz") as z:
        return z["train_noisy"].astype(np.int64)


def F_vekili(ad: str, cross_entropy):
    """torch.nn.functional'ın gerçek bir modül kopyası; yalnız cross_entropy değiştirilir.
    Modül tipinde (ModuleType) olduğu için torch.compile/dynamo, derlenmiş forward'daki F.conv2d'yi aynı
    yerleşik fonksiyon olarak görür (conv2d, pad vb. aynı nesneler)."""
    import torch.nn.functional as F
    m = types.ModuleType(ad)
    m.__dict__.update({k: v for k, v in F.__dict__.items() if k not in ("__name__", "__spec__", "__loader__")})
    m.cross_entropy = cross_entropy
    m._orijinal_F = F
    return m


def kos(argv, varyant_adi, rakip_kancasi=None, main_kancasi=None, son_islem=None):
    """argv: --kosul K --seed S --run-dir RD (RUN_DIR ortam değişkeni de kabul)."""
    import argparse
    ap = argparse.ArgumentParser(description=f"{varyant_adi} varyant koşucusu (köprü sarmalayıcı)")
    ap.add_argument("--kosul", choices=KOSULLAR, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", default=os.environ.get("RUN_DIR"))
    a = ap.parse_args(argv)
    if not a.run_dir:
        ap.error("--run-dir (veya RUN_DIR) zorunlu")
    rd = Path(a.run_dir).resolve()
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    kopru = _modul_yukle("rakip_kos", KOPRU)
    import runpy as _runpy
    durum = {"G": None, "run_path_cagri": 0}

    def run_path(path, *args, **kw):
        g = _runpy.run_path(path, *args, **kw)
        G = g["main"].__globals__  # rakibin GERÇEK global ad alanı (köprü de aynısını alır)
        durum["G"] = G
        durum["run_path_cagri"] += 1
        if rakip_kancasi is not None:
            rakip_kancasi(G)
        if main_kancasi is not None:
            G["main"] = main_kancasi(G["main"], G)
        return g  # g["main"] orijinal → köprünün G = g["main"].__globals__ ataması aynı kalır

    kopru.runpy = types.SimpleNamespace(run_path=run_path)
    sys.argv = [str(KOPRU), "--mod", "gurultu", "--kosul", a.kosul, "--seed", str(a.seed), "--run-dir", str(rd)]
    rc = kopru.main()
    if rc != 0:
        return rc
    assert durum["run_path_cagri"] == 1, "köprü rakibi beklenmedik sayıda yükledi"

    # ===================== DEĞERLENDİRİCİ TARAFI (eğitim bitti) =====================
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    bilgi = json.loads((rd / "kosum_bilgi.json").read_text(encoding="utf-8"))
    ha = _modul_yukle("hata_analizi", HATA_ANALIZI)
    import torch
    temiz50k = torch.load(DATA / "cifar10" / "train.pt", map_location="cpu", weights_only=False)["labels"]
    temiz50k = np.asarray(temiz50k).astype(np.int64)
    split = json.loads((DATA / "splits" / "split_seed0.json").read_text(encoding="utf-8"))
    tr_idx, va_idx = np.asarray(split["train_idx"]), np.asarray(split["val_idx"])
    y_tr, y_va = temiz50k[tr_idx], temiz50k[va_idx]
    with np.load(rd / "preds.npz") as P:
        pv = P["val_tta2"].astype(np.float64)
    pv /= pv.sum(1, keepdims=True)
    pred_v = pv.argmax(1)
    assert abs((pred_v == y_va).mean() - metrics["val_acc"]) < 6e-4
    ek = {"ece_val_tta2": float(ha.ece(pv, y_va))}
    kacak = []
    for ad, (src, tgt) in ha.CIFTLER.items():
        x = float((pred_v[y_va == src] == tgt).mean())
        ek[f"val_kacak_{ad}"] = x
        kacak.append(x)
    ek["val_kacak_ort5"] = float(np.mean(kacak))
    ebeveyn = ebeveyn_dizini(a.kosul, a.seed).name
    ek["ebeveyn_run_id"] = ebeveyn
    ek["varyant_kodu"] = varyant_adi
    bilgi_ek = {"varyant_kodu": varyant_adi, "ebeveyn_run_id": ebeveyn,
                "sarmalayici": str(Path(__file__).relative_to(WS)), "sarmalayici_sha256": sha256(Path(__file__))}
    if son_islem is not None:
        m_ek, b_ek = son_islem(rd=rd, kosul=a.kosul, seed=a.seed, y_tr=y_tr, y_va=y_va, pred_v=pred_v, G=durum["G"])
        ek.update(m_ek)
        bilgi_ek.update(b_ek)
    ek["surec_duvar_sn"] = round(time.time() - t0, 2)
    assert not any(k.startswith("test_") for k in list(metrics) + list(ek)), "K4'te test_ anahtarı yasak"
    metrics.update(ek)
    bilgi.update(bilgi_ek)
    atomik_json(rd / "metrics.json", metrics)
    atomik_json(rd / "kosum_bilgi.json", bilgi)
    print(f"[{varyant_adi}] {a.kosul} s{a.seed}: val_acc={metrics['val_acc']:.4f} ece={ek['ece_val_tta2']:.4f} "
          f"degisiklik_devrede={metrics.get('degisiklik_devrede')} ebeveyn={ebeveyn} duvar={ek['surec_duvar_sn']}s")
    return 0
