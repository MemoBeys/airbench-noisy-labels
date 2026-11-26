#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos.py — airbench94_muon.py (cifar10-airbench @ 4c1b6d1, DEĞİŞTİRİLMEDEN) için metrik köprüsü.
Tek koşum = tek süreç; kosum.py ile sarmalanır.

  python scripts/rakip_kos.py --mod rep     --seed 0 --run-dir {RUN_DIR}
  python scripts/rakip_kos.py --mod gurultu --kosul sym40 --seed 0 --run-dir {RUN_DIR}

Rakip nasıl çağrılır: runpy.run_path ile modül olarak yüklenir (__main__ bloğu çalışmaz). Rakibin kendi
`main(run, model)` fonksiyonu, kendi `CifarNet`'i, `infer`'ı ve Muon'u aynen kullanılır. Köprü rakibin
global ad alanında yalnız şu üç adı sarmalar (hesaplanan fonksiyon değişmez; README "birebirlik" bölümü):
  * print_training_details : kayıt alır (epoch, adım, loss, süre), progress.json yazar, sonra ORİJİNALİ çağırır.
  * evaluate               : ORİJİNAL infer'ı çağırır, logit'leri saklar, orijinalle aynı doğruluk ifadesini döndürür.
  * CifarLoader            : (yalnız --mod gurultu) ORİJİNAL CifarLoader("…/cifar10", train=True) kurulur, sonra
                             train45k veya val5k alt kümesi seçilir. Etiket olarak train_noisy veya val_noisy verilir.
                             test.pt bu modda hiç açılmaz (torch.load koruması bunu zorlar).

Modlar
  rep     : resmî protokol. 50k temiz train, resmî 10k test, TTA level 2. metrics.json'a {"rep_acc": …} yazılır.
            konu.md'deki replikasyon istisnası bu moddur. Test görüntüsü yalnız bu modda yüklenir.
  gurultu : train = train45k görüntüleri + noisy/<kosul>_s<seed>.npz['train_noisy']. Rakibin her epoch yaptığı
            "test" değerlendirmesi val5k'ya gider (etiket: val_noisy). Whitening ilk 5000 TRAIN45K görüntüsünden
            başlatılır. Temiz etiket ve mask YALNIZ eğitim bittikten sonra, değerlendirici bölümünde okunur.

Ortam: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (torch import'undan önce) + model.compile() varsayılan mod.
Gerekçe: env/KURULUM.md. 4 GB GPU'da max-autotune ve eager OOM veriyor.
Seed: random/numpy/torch(+cuda) bağlanır. Rakibin kendisi seed koymaz.
Isınma: rakibin __main__'indeki gibi önce main("warmup", model) çalışır (rastgele etiketle derleme ısınması),
sonra gerçek koşum yapılır. Derleme/ısınma süresi ile eğitim süresi ayrı raporlanır.

Çıktılar ({RUN_DIR}):
  metrics.json     standart sözlük (val_acc ana metrik; rep modunda rep_acc). Test metriği yok (rep istisnası hariç).
  progress.json    {"adim","loss","val_noisy_acc"|"rep_acc_notta",…}. kosum.py --kural bu dosyayı okur.
  egri.json        epoch başına eğri (temiz-val ve gürültülü-val, TTA'sız). Yalnız gurultu modu.
  preds.npz        float16 softmax: val_tta2, val_notta, train_tta2, train_notta (train45k/val5k split sırasıyla).
                   Yalnız gurultu modu. rep modunda test tahmini saklanmaz (K5 kilidi).
  kosum_bilgi.json mod/koşul/sürüm/hash/derleme modu/önbellek gibi metin bilgileri.
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # torch import'undan ÖNCE (env/KURULUM.md)

import argparse
import hashlib
import json
import platform
import random
import runpy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
RAKIP_DIR = WS / "rakip" / "airbench"
RAKIP = RAKIP_DIR / "airbench94_muon.py"
RAKIP_COMMIT = "4c1b6d1e3889b037efadcfd5c0ea65b246592362"
DATA = WS / "data"
KOSULLAR = ["sym0", "sym10", "sym20", "sym40", "asym20", "asym40", "c10n-worst", "c10n-aggre"]  # N01 (2026-11-26): c10n-* yalnız ekleme
TTA_SEVIYESI = 2  # rakibin raporladığı doğruluk (airbench94_muon.py satır 427)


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


def rakip_pin_dogrula():
    """R1/R2: rakip deposu pinli commit'te ve temiz mi?"""
    head = subprocess.run(["git", "-C", str(RAKIP_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    kirli = subprocess.run(["git", "-C", str(RAKIP_DIR), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    if head != RAKIP_COMMIT:
        raise SystemExit(f"HATA: rakip commit {head!r} != pinli {RAKIP_COMMIT}")
    if kirli:
        raise SystemExit(f"HATA: rakip/airbench değiştirilmiş (R2 ihlali):\n{kirli}")
    return head


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mod", choices=["rep", "gurultu"], required=True)
    ap.add_argument("--kosul", choices=KOSULLAR, default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", default=os.environ.get("RUN_DIR"))
    a = ap.parse_args()
    if a.mod == "gurultu" and a.kosul is None:
        ap.error("--mod gurultu için --kosul zorunlu")
    if a.mod == "rep" and a.kosul is not None:
        ap.error("--mod rep koşul almaz (resmî 50k temiz protokol)")
    if not a.run_dir:
        ap.error("--run-dir (veya RUN_DIR ortam değişkeni) zorunlu")
    rd = Path(a.run_dir).resolve()
    rd.mkdir(parents=True, exist_ok=True)

    commit = rakip_pin_dogrula()

    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():  # sessiz CPU düşüşü YOK
        print("HATA: CUDA yok; rakip yalnız GPU'da koşulur (rc=97)")
        return 97
    cihaz = f"cuda:0 / {torch.cuda.get_device_name(0)}"

    # ---- seed bağlama (rakip seed koymuyor; tüm RNG'ler cuda üzerinde: randperm, rand, randint, init) ----
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)          # CPU + tüm CUDA cihazları
    torch.cuda.manual_seed_all(a.seed)

    # ---- veri (gurultu): YALNIZ eğitim yolunun görebileceği diziler ----
    bilgi = {"mod": a.mod, "kosul": a.kosul, "seed": a.seed, "rakip_commit": commit,
             "rakip_sha256": sha256(RAKIP), "torch": torch.__version__, "cuda": torch.version.cuda,
             "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(),
             "cihaz": cihaz, "compile_modu": "model.compile() varsayılan (mode=None)",
             "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
             "inductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR", "(varsayılan /tmp/torchinductor_$USER)"),
             "tta_seviyesi": TTA_SEVIYESI, "makine": platform.node()}
    if a.mod == "gurultu":
        split_yol = DATA / "splits" / "split_seed0.json"
        split = json.loads(split_yol.read_text(encoding="utf-8"))
        npz_yol = DATA / "noisy" / f"{a.kosul}_s{a.seed}.npz"
        manifest = json.loads((DATA / "data_manifest.json").read_text(encoding="utf-8"))
        bek_sha = manifest["gurultu"]["kosullar"][f"{a.kosul}_s{a.seed}"]["npz_sha256"]
        gerc_sha = sha256(npz_yol)
        if gerc_sha != bek_sha:
            raise SystemExit(f"HATA: {npz_yol.name} sha256 {gerc_sha} != manifest {bek_sha}")
        split_sha = sha256(split_yol)
        with np.load(npz_yol) as z:  # eğitim yolu: YALNIZ train_noisy ve val_noisy okunur
            if str(z["split_sha256"]) != split_sha:
                raise SystemExit("HATA: npz split_sha256 split dosyasıyla uyuşmuyor")
            train_noisy_np = z["train_noisy"].astype(np.int64)
            val_noisy_np = z["val_noisy"].astype(np.int64)
        train_idx_np = np.asarray(split["train_idx"], dtype=np.int64)
        val_idx_np = np.asarray(split["val_idx"], dtype=np.int64)
        assert len(train_idx_np) == 45000 == len(train_noisy_np) and len(val_idx_np) == 5000 == len(val_noisy_np)
        bilgi.update({"npz": str(npz_yol.relative_to(WS)), "npz_sha256": gerc_sha, "split_sha256": split_sha})
        TRAIN_IDX = torch.from_numpy(train_idx_np).cuda()
        VAL_IDX = torch.from_numpy(val_idx_np).cuda()
        TRAIN_NOISY = torch.from_numpy(train_noisy_np).cuda()
        VAL_NOISY = torch.from_numpy(val_noisy_np).cuda()

        # K5 kilidi: bu süreçte test.pt'nin açılması yasak
        _orig_load = torch.load

        def korumali_load(f, *args, **kw):
            if isinstance(f, (str, os.PathLike)) and Path(f).name == "test.pt":
                raise RuntimeError("K5 KİLİDİ: --mod gurultu sürecinde test.pt yüklenemez")
            return _orig_load(f, *args, **kw)
        torch.load = korumali_load

    # ---- rakibi yükle (değiştirilmeden) ----
    os.chdir(DATA)  # rakip veriyi göreli "cifar10/" yolundan okur (rep modu)
    g = runpy.run_path(str(RAKIP), run_name="rakip_kos")
    G = g["main"].__globals__  # rakibin GERÇEK global ad alanı (run_path kopya döndürür)
    orig_ptd, orig_infer, OrigLoader = G["print_training_details"], G["infer"], G["CifarLoader"]

    durum = {"faz": None, "epochs": [], "epoch_logits": [], "son_logits": {}, "t0": time.time()}

    def print_training_details(variables, is_final_entry):
        """Kayıt + progress.json; ardından ORİJİNAL yazdırıcı."""
        kayit = {k: variables.get(k) for k in ("epoch", "step", "train_acc", "val_acc", "tta_val_acc", "time_seconds")}
        if not is_final_entry and variables.get("outputs") is not None:
            with torch.no_grad():  # son eğitim batch'inin LS-CE'si (ortalama; rakip 'sum' ile backward yapar)
                kayit["loss"] = F.cross_entropy(variables["outputs"].float(), variables["labels"],
                                                label_smoothing=0.2).item()
        if durum["faz"] == "gercek":
            durum["epochs"].append(kayit)
        pr = {"faz": durum["faz"], "adim": kayit["step"], "epoch": kayit["epoch"],
              "gecen_sn": round(time.time() - durum["t0"], 1)}
        if "loss" in kayit:
            pr["loss"] = kayit["loss"]
        if durum["faz"] == "gercek":  # ısınma (rastgele etiket) değerleri alt sınır kuralına girmesin
            pr["train_acc_son_batch"] = kayit["train_acc"]
            pr["rep_acc_notta" if a.mod == "rep" else "val_noisy_acc"] = kayit["val_acc"]
        atomik_json(rd / "progress.json", pr)
        return orig_ptd(variables, is_final_entry)

    def evaluate(model, loader, tta_level=0):
        """Orijinal evaluate (satır 332-334) ile aynı ifade; ek olarak logit'ler saklanır."""
        logits = G["infer"](model, loader, tta_level)
        if durum["faz"] == "gercek":
            durum["son_logits"][tta_level] = logits.float()
            if tta_level == 0:
                durum["epoch_logits"].append(logits.float())
        return (logits.argmax(1) == loader.labels).float().mean().item()

    def alt_kume_yukleyici(idx, etiket, egitim, batch_size, aug):
        """ORİJİNAL CifarLoader ile 50k train.pt yüklenir (aynı dönüşüm: half/255, NCHW, channels_last), sonra alt
        küme seçilir. Görüntü dönüşümü örnek başına olduğu için 'önce dönüştür, sonra indeksle' eşdeğerdir."""
        L = OrigLoader(str(DATA / "cifar10"), train=True, batch_size=batch_size, aug=aug)
        L.images = L.images[idx].contiguous(memory_format=torch.channels_last)
        L.labels = etiket.clone()
        L.drop_last = egitim  # orijinal: drop_last = shuffle = train
        L.shuffle = egitim
        return L

    def CifarLoaderKopru(path, train=True, batch_size=500, aug=None):
        if train:
            return alt_kume_yukleyici(TRAIN_IDX, TRAIN_NOISY, True, batch_size, aug)
        return alt_kume_yukleyici(VAL_IDX, VAL_NOISY, False, batch_size, aug)  # "test_loader" → val5k (gürültülü etiket)

    G["print_training_details"] = print_training_details
    G["evaluate"] = evaluate
    if a.mod == "gurultu":
        G["CifarLoader"] = CifarLoaderKopru

    # ---- model (rakibin __main__'i ile aynı; derleme modu farkı: KURULUM.md) ----
    model = G["CifarNet"]().cuda().to(memory_format=torch.channels_last)
    model.compile()
    param_sayisi = sum(p.numel() for p in model.parameters())

    G["print_columns"](G["logging_columns_list"], is_head=True)
    durum["faz"] = "warmup"
    t = time.time()
    G["main"]("warmup", model)
    torch.cuda.synchronize()
    derleme_isinma_sn = time.time() - t

    torch.cuda.reset_peak_memory_stats()
    durum["faz"] = "gercek"
    t = time.time()
    tta_acc = G["main"](a.seed, model)
    torch.cuda.synchronize()
    kosum_duvar_sn = time.time() - t
    tepe_gb = torch.cuda.max_memory_allocated() / 1e9
    son = durum["epochs"][-1]
    egitim_sure_sn = float(son["time_seconds"])  # rakibin kendi zamanlaması: whiten init + eğitim + TTA (GPU olayları)
    adim = int(durum["epochs"][-2]["step"]) if len(durum["epochs"]) >= 2 else None
    n_epoch = sum(1 for e in durum["epochs"] if e["epoch"] != "eval")

    ortak = {"egitim_sure_sn": round(egitim_sure_sn, 3), "kosum_duvar_sn": round(kosum_duvar_sn, 2),
             "derleme_isinma_sn": round(derleme_isinma_sn, 2),
             "derleme_tahmini_sn": round(derleme_isinma_sn - kosum_duvar_sn, 2),
             "tepe_bellek_gb": round(tepe_gb, 3), "param_sayisi": int(param_sayisi),
             "adim_sayisi": adim, "epoch_sayisi": n_epoch, "tta_seviyesi": TTA_SEVIYESI, "seed": a.seed,
             "cihaz": cihaz}

    if a.mod == "rep":
        rep_notta = float(durum["epochs"][-2]["val_acc"])  # son epoch, TTA'sız (rakibin val_acc sütunu)
        metrics = {"rep_acc": float(tta_acc), "rep_acc_notta": rep_notta, **ortak}
        atomik_json(rd / "metrics.json", metrics)
        atomik_json(rd / "kosum_bilgi.json", bilgi)
        print(f"[rakip_kos] rep s{a.seed}: rep_acc={tta_acc:.4f} notta={rep_notta:.4f} "
              f"egitim={egitim_sure_sn:.1f}s duvar={kosum_duvar_sn:.1f}s isinma+derleme={derleme_isinma_sn:.1f}s")
        return 0

    # =====================================================================================
    # DEĞERLENDİRİCİ (yöntem değil): temiz etiket ve mask YALNIZ buradan sonra okunur
    # =====================================================================================
    torch.load = _orig_load  # train.pt etiketleri (temiz) CPU'ya
    temiz50k = _orig_load(DATA / "cifar10" / "train.pt", map_location="cpu")["labels"].numpy().astype(np.int64)
    torch.load = korumali_load
    with np.load(npz_yol) as z:
        train_mask = z["train_mask"].astype(bool)
        val_mask = z["val_mask"].astype(bool)
    temiz_tr, temiz_val = temiz50k[train_idx_np], temiz50k[val_idx_np]
    if a.kosul == "sym0":  # sym0 = temiz etiket olmalı
        assert (train_noisy_np == temiz_tr).all() and (val_noisy_np == temiz_val).all(), "sym0 temiz değil!"
        assert not train_mask.any() and not val_mask.any()
    assert (train_mask == (train_noisy_np != temiz_tr)).all() and (val_mask == (val_noisy_np != temiz_val)).all()

    def acc(pred, y, m=None):
        if m is not None:
            if m.sum() == 0:
                return None
            pred, y = pred[m], y[m]
        return float((pred == y).mean())

    val2 = durum["son_logits"][2].cpu()
    val0 = durum["epoch_logits"][-1].cpu()
    p2, p0 = val2.argmax(1).numpy(), val0.argmax(1).numpy()
    val_noisy_acc = acc(p2, val_noisy_np)
    assert abs(val_noisy_acc - tta_acc) < 1e-6, (val_noisy_acc, tta_acc)  # köprü tutarlılığı: rakibin döndürdüğüyle aynı

    # train45k üzerinde tahmin (ezber ölçümü) — eğitim bittikten sonra, augmentasyonsuz
    Ltr = alt_kume_yukleyici(TRAIN_IDX, TRAIN_NOISY, False, 2000, None)
    tr0 = orig_infer(model, Ltr, 0).float().cpu()
    tr2 = orig_infer(model, Ltr, 2).float().cpu()
    del Ltr
    torch.cuda.empty_cache()
    t0p, t2p = tr0.argmax(1).numpy(), tr2.argmax(1).numpy()

    egri = []
    for e, lg in zip([x for x in durum["epochs"] if x["epoch"] != "eval"], durum["epoch_logits"]):
        pe = lg.argmax(1).cpu().numpy()
        egri.append({"epoch": e["epoch"], "adim": e["step"], "loss_son_batch": e.get("loss"),
                     "train_acc_son_batch": e["train_acc"], "val_acc_notta": acc(pe, temiz_val),
                     "val_noisy_acc_notta": acc(pe, val_noisy_np), "time_seconds": e["time_seconds"]})
    atomik_json(rd / "egri.json", egri)
    en_iyi = max(egri, key=lambda r: r["val_acc_notta"])

    metrics = {
        "val_acc": acc(p2, temiz_val),                 # ANA METRİK: temiz-val, TTA2
        "val_noisy_acc": val_noisy_acc,                # gürültülü-val, TTA2 (yöntemlerin görebildiği)
        "val_acc_notta": acc(p0, temiz_val),
        "val_noisy_acc_notta": acc(p0, val_noisy_np),
        "train_fit_noisy": acc(t0p, train_noisy_np, train_mask),          # ezber: gürültülü örnekte tahmin == gürültülü etiket
        "train_fit_true_on_noisy": acc(t0p, temiz_tr, train_mask),        # gürültülü örnekte tahmin == gerçek etiket
        "train_acc_clean_subset": acc(t0p, temiz_tr, ~train_mask),        # temiz örneklerde doğruluk
        "train_acc_gozlenen": acc(t0p, train_noisy_np),                   # tüm train45k, verilen etikete uyum
        "train_fit_noisy_tta2": acc(t2p, train_noisy_np, train_mask),
        "train_fit_true_on_noisy_tta2": acc(t2p, temiz_tr, train_mask),
        "train_acc_clean_subset_tta2": acc(t2p, temiz_tr, ~train_mask),
        "val_acc_notta_en_iyi_epoch_deger": en_iyi["val_acc_notta"],      # kehanet (temiz-val ile seçim), yalnız analiz
        "val_acc_notta_en_iyi_epoch": int(en_iyi["epoch"]),
        "n_train": int(len(train_noisy_np)), "n_gurultulu_train": int(train_mask.sum()),
        "n_val": int(len(val_noisy_np)), "n_gurultulu_val": int(val_mask.sum()),
        **ortak,
        "alt_grup": {f"sinif_{c}": acc(p2[temiz_val == c], temiz_val[temiz_val == c]) for c in range(10)},
    }
    metrics = {k: v for k, v in metrics.items() if v is not None}  # sym0'da gürültülü alt küme yok → anahtar yazılmaz

    sm = lambda x: torch.softmax(x, 1).numpy().astype(np.float16)
    np.savez_compressed(rd / "preds.npz", val_tta2=sm(val2), val_notta=sm(val0), train_tta2=sm(tr2), train_notta=sm(tr0),
                        val_idx=val_idx_np.astype(np.int32), train_idx=train_idx_np.astype(np.int32))
    atomik_json(rd / "metrics.json", metrics)
    atomik_json(rd / "kosum_bilgi.json", bilgi)
    print(f"[rakip_kos] gurultu {a.kosul} s{a.seed}: val_acc={metrics['val_acc']:.4f} val_noisy_acc={val_noisy_acc:.4f} "
          f"notta={metrics['val_acc_notta']:.4f} fit_noisy={metrics.get('train_fit_noisy')} "
          f"egitim={egitim_sure_sn:.1f}s duvar={kosum_duvar_sn:.1f}s isinma+derleme={derleme_isinma_sn:.1f}s tepe={tepe_gb:.2f}GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
