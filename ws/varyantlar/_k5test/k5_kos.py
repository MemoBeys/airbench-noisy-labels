#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_kos.py — K5 TEST koşucusu (test BİR KEZ). Tek süreç = bir (yöntem, koşul) GRUBU; içinde seed'ler ardışık eğitilir.

  python varyantlar/_k5test/k5_kos.py --yontem {baseline,h02-relabel,h04-cleanlab} --kosul K --seedler 0,1,2,3,4 \
         --grup-dir {RUN_DIR} [--kuru-val]

EĞİTİM YOLU = val koşumlarıyla aynı kod, DEĞİŞTİRİLMEDEN çağrılır:
  baseline     → scripts/rakip_kos.py main()   (--mod gurultu --kosul K --seed S --run-dir <grup>/s<S>)
  h02-relabel  → varyantlar/h02-relabel/kos.py main(argv)   (öğretmen = aynı (K,S) baseline VAL koşumunun train_tta2'si)
  h04-cleanlab → varyantlar/h04-cleanlab/kos.py main(argv)  (K=4 kat + cleanlab + son eğitim)
Bu süreç yalnız şu üç SÜREÇ-DÜZEYİ şeyi değiştirir (airbench'in kendi __main__ deseni: model bir kez derlenir, run'lar
ardışık main(run, model) ile koşar; rakip main() her run başında model.reset() + init_whiten yapar):
  1. runpy.run_path(RAKIP) önbelleklenir: rakip modülü bir kez çalıştırılır; sonraki seed'lerde rakibin GERÇEK global ad
     alanı (G) ilk yüklemedeki bozulmamış anlık görüntüye geri yüklenir (köprü/varyant sarmalayıcıları üst üste binmesin),
     sonra köprü ve varyant kancaları her seed'de yeniden uygulanır (val koşumlarındaki sırayla).
  2. G["CifarNet"] → ilk çağrıda gerçek CifarNet; sonraki seed'lerde AYNI (derlenmiş) örnek döner, model.compile() no-op.
     (yeniden derleme yok; ağırlıklar rakip main()'in model.reset()'i ile sıfırlanır.)
  3. Isınma (rastgele etiketli derleme ısınması) yalnız grubun İLK seed'inde koşar. Her seed'de, ısınma adımının hemen
     ardından (koşulsun ya da atlansın) RNG'ler o seed ile yeniden bağlanır → her seed'in gerçek eğitimi "seed bağlandı →
     rakip main(seed)" ile başlar (grup içinde tek tip). Val koşumlarından tek fark: gerçek koşum öncesi RNG durumu
     ısınma tüketimi SONRASI değil, taze seed durumudur (dağılımsal eşdeğerlik kuru-koşuyla gösterildi; README).
  H04 için ek: KS.F_vekili aynı modül nesnesini döndürecek şekilde önbelleklenir (cross_entropy kapanışı seed'e göre
  güncellenir) — derlenmiş forward'ın global F koruması her seed'de yeniden derleme tetiklemesin (cache_size_limit).

DEĞERLENDİRİCİ (eğitim bittikten sonra, her seed için): köprü kendi metrics.json'unu (val_acc = temiz-val TTA2 dahil) yazar;
ardından AYNI eğitilmiş model (önbellekteki örnek) ile:
  * gerçek mod : data/cifar10/test.pt (sha256 manifestle doğrulanır) rakibin ORİJİNAL CifarLoader(train=False) ile
                 yüklenir; rakibin infer(model, ·, 2) ve infer(·, 0)'ı → test_acc (TTA2), test_acc_notta. Test etiketi
                 yalnız burada, eğitimden sonra okunur; eğitim süresince köprünün test.pt kilidi (korumali_load) açıktır.
  * --kuru-val : AYNI test-yolu kodu, test.pt yerine val5k (train.pt[val_idx], TEMİZ etiket) ile çağrılır. Süreç boyunca
                 test.pt yüklemesi yasaktır (istisna). Beklenen: test_acc == val_acc, test_acc_notta == val_acc_notta,
                 test_sinif_c == val_sinif_c (aynı model, aynı veri, aynı fonksiyon). Çıktı runs/ dışına yazılmalıdır.
Yazılanlar (<grup>/s<S>/): metrics.json (köprü + test_* + k5_*; alt_grup = val_sinif_* + test_sinif_*), preds_test.npz
(float16 softmax test_tta2/test_notta), kosum_bilgi.json (+k5 bölümü), K5_TAMAM.json (metrics sha256 — ayristir.py bunu
arar). Grup dizinine: progress.json (aktif seed'in progress'inin aynası; kosum.py --kural bunu okur), metrics.json (grup
özeti; test_*/val_* YOK), k5_grup.json. Bir seed çökerse sonraki seed'lere geçilir; çıkış kodu 1 (kısmi), yarım seed'in
K5_TAMAM'ı yazılmaz.
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # torch import'undan ÖNCE (env/KURULUM.md)

import argparse
import gc
import hashlib
import importlib.util
import json
import platform
import random
import runpy
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
ORTAK = WS / "varyantlar" / "_ortak"
KOPRU = WS / "scripts" / "rakip_kos.py"
RAKIP = WS / "rakip" / "airbench" / "airbench94_muon.py"
HATA_ANALIZI = WS / "scripts" / "hata_analizi.py"
DATA = WS / "data"
REF_YOL = Path(__file__).resolve().with_name("val_referans.json")
YONTEM_KODU = {"baseline": None,
               "h02-relabel": WS / "varyantlar" / "h02-relabel" / "kos.py",
               "h04-cleanlab": WS / "varyantlar" / "h04-cleanlab" / "kos.py"}
KOSULLAR = ["sym0", "sym20", "sym40", "asym20", "asym40"]
SIGMA_TABAN = 0.0025  # val_z_valref paydası tabanı (README)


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


def modul_yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yontem", choices=list(YONTEM_KODU), required=True)
    ap.add_argument("--kosul", choices=KOSULLAR, required=True)
    ap.add_argument("--seedler", default="0,1,2,3,4")
    ap.add_argument("--grup-dir", default=os.environ.get("RUN_DIR"))
    ap.add_argument("--kuru-val", action="store_true", help="test yolu val5k ile (test.pt AÇILMAZ); çıktı runs/ dışına")
    a = ap.parse_args()
    if not a.grup_dir:
        ap.error("--grup-dir (veya RUN_DIR) zorunlu")
    seedler = [int(x) for x in a.seedler.split(",") if x.strip() != ""]
    assert seedler and len(set(seedler)) == len(seedler)
    gd = Path(a.grup_dir).resolve()
    gd.mkdir(parents=True, exist_ok=True)
    kuru = bool(a.kuru_val)
    if kuru:
        assert (WS / "runs") not in gd.parents, "kuru koşu çıktısı WS/runs altına yazılamaz (test_ anahtarları val'den)"
    t_grup = time.time()
    ref_tum = json.loads(REF_YOL.read_text(encoding="utf-8"))
    ref = ref_tum["referans"][f"{a.yontem}-{a.kosul}"]

    import torch
    import torch.nn.functional as F_  # noqa: F401  (rakip import sırası ile aynı modül önbelleği)
    if not torch.cuda.is_available():
        print("HATA: CUDA yok (rc=97)")
        return 97
    cihaz = f"cuda:0 / {torch.cuda.get_device_name(0)}"
    from torch._dynamo.utils import counters as dyn_sayac
    # Val süreçlerinde forward ≤7 önbellek girdisi kullandı (kuru-koşu: TORCH_LOGS=recompiles); sınır 8'e yakın olduğundan
    # eager'a düşmeyi önlemek için yükseltilir. Val'de hiç aşılmadığından derlenmiş sayısal yolu değiştirmez.
    torch._dynamo.config.cache_size_limit = 32

    _gercek_load = torch.load
    if kuru:
        def TRUE_LOAD(f, *ar, **kw):  # kuru koşuda test.pt süreç boyunca YASAK
            if isinstance(f, (str, os.PathLike)) and Path(f).name == "test.pt":
                raise RuntimeError("KURU KOŞU: test.pt açılamaz")
            return _gercek_load(f, *ar, **kw)
    else:
        TRUE_LOAD = _gercek_load
    torch.load = TRUE_LOAD

    sys.path.insert(0, str(ORTAK))
    import kopru_sarmal as KS  # varyant kodları da aynı modül nesnesini kullanır (sys.modules)

    # ---------------- süreç-düzeyi değişiklik 1/2/3 (docstring) ----------------
    C = {"g": None, "G": None, "snap": None, "orig_main": None, "RealNet": None, "model": None, "cagri": 0}
    S = {"seed": None, "isindi": False, "isinma_sn": None, "bu_seedde_isinma": 0, "baglama": 0}

    def seed_bagla(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

    def main_k5(run, model):
        if run == "warmup":
            r = None
            if not S["isindi"]:
                t = time.time()
                r = C["orig_main"]("warmup", model)
                torch.cuda.synchronize()
                S["isinma_sn"] = round(time.time() - t, 2)
                S["isindi"] = True
                S["bu_seedde_isinma"] = 1
            else:
                S["bu_seedde_isinma"] = 0
            seed_bagla(S["seed"])
            S["baglama"] += 1
            return r
        return C["orig_main"](run, model)

    def cifarnet_k5(*ar, **kw):
        if C["model"] is None:
            C["model"] = C["RealNet"](*ar, **kw)
            return C["model"]
        m = C["model"]
        if "compile" not in m.__dict__:
            m.__dict__["compile"] = lambda *x, **y: None  # zaten derlendi; yeniden derleme yok
        return m

    _orig_run_path = runpy.run_path

    def run_path_k5(path, *ar, **kw):
        if Path(path).resolve() != RAKIP.resolve():
            return _orig_run_path(path, *ar, **kw)
        if C["g"] is None:
            g = _orig_run_path(path, *ar, **kw)
            G = g["main"].__globals__
            C.update(g=g, G=G, snap=dict(G), orig_main=G["main"], RealNet=G["CifarNet"])
        else:
            G = C["G"]
            # Yalnız anlık görüntüdeki adlar geri yüklenir (köprü/varyant sarmalayıcıları yeniden uygulanacak). Fazla
            # anahtarlar SİLİNMEZ: dynamo derlenmiş kodun globallerine kendi yardımcılarını ekler (__compiled_fn_N,
            # __builtins_dict___N); silinirse koruma KeyError → her seed'de yeniden derleme → cache_size_limit → eager
            # (kuru-koşu 1 bulgusu, README).
            G.update(C["snap"])
        G["main"] = main_k5
        G["CifarNet"] = cifarnet_k5
        C["cagri"] += 1
        return C["g"]  # g["main"] ORİJİNAL → köprü/KS: G = g["main"].__globals__

    runpy.run_path = run_path_k5

    _orig_Fv = KS.F_vekili
    _Fv = {}

    def F_vekili_k5(ad, cross_entropy):
        m = _Fv.get(ad)
        if m is None:
            m = _Fv[ad] = _orig_Fv(ad, cross_entropy)
        else:
            m.cross_entropy = cross_entropy
        return m

    KS.F_vekili = F_vekili_k5

    def forward_girdi():
        try:
            from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list
            return len(_debug_get_cache_entry_list(C["RealNet"].forward.__code__))
        except Exception:
            return -1

    # ---------------- yöntem koşucusu (val koşumlarıyla aynı giriş noktaları) ----------------
    if a.yontem == "baseline":
        def kos_seed(s, rd):
            kopru = modul_yukle("rakip_kos", KOPRU)
            sys.argv = [str(KOPRU), "--mod", "gurultu", "--kosul", a.kosul, "--seed", str(s), "--run-dir", str(rd)]
            return kopru.main()
    else:
        VM = modul_yukle("k5_" + a.yontem.replace("-", "_"), YONTEM_KODU[a.yontem])

        def kos_seed(s, rd):
            return VM.main(["--kosul", a.kosul, "--seed", str(s), "--run-dir", str(rd)])

    ha = modul_yukle("hata_analizi", HATA_ANALIZI)
    split = json.loads((DATA / "splits" / "split_seed0.json").read_text(encoding="utf-8"))
    val_idx_np = np.asarray(split["val_idx"], dtype=np.int64)
    manifest = json.loads((DATA / "data_manifest.json").read_text(encoding="utf-8"))
    test_sha_bek = manifest["pt"]["test"]["sha256_file"]

    # ---------------- progress aynası (kosum.py --kural grup dizinindeki progress.json'u okur) ----------------
    dur = threading.Event()

    def ayna():
        while not dur.wait(3):
            s = S["seed"]
            if s is None:
                continue
            pj = gd / f"s{s}" / "progress.json"
            try:
                if pj.exists():
                    d = json.loads(pj.read_text(encoding="utf-8"))
                    d["k5_seed"] = s
                    atomik_json(gd / "progress.json", d)
            except Exception:
                pass

    threading.Thread(target=ayna, daemon=True).start()

    # ---------------- DEĞERLENDİRİCİ: test yolu ----------------
    def test_degerlendir(model):
        OrigLoader, infer = C["snap"]["CifarLoader"], C["snap"]["infer"]
        torch.load = TRUE_LOAD
        if kuru:
            L = OrigLoader(str(DATA / "cifar10"), train=True, batch_size=2000, aug=None)
            VI = torch.from_numpy(val_idx_np).cuda()
            L.images = L.images[VI].contiguous(memory_format=torch.channels_last)
            L.labels = L.labels[VI].clone()  # TEMİZ val etiketi (değerlendirici)
            L.drop_last = False
            L.shuffle = False
            kaynak = "KURU: val5k (train.pt[val_idx], temiz etiket) — test.pt AÇILMADI"
            dosya_sha = None
        else:
            yol = DATA / "cifar10" / "test.pt"
            dosya_sha = sha256(yol)
            if dosya_sha != test_sha_bek:
                raise RuntimeError(f"test.pt sha256 {dosya_sha} != manifest {test_sha_bek}")
            L = OrigLoader(str(DATA / "cifar10"), train=False, batch_size=2000)  # rakibin rep-modu test yükleyicisi
            assert len(L.images) == 10000 and len(L.labels) == 10000
            kaynak = "resmî CIFAR-10 test10k (data/cifar10/test.pt)"
        lg2 = infer(model, L, 2).float()
        lg0 = infer(model, L, 0).float()
        acc_rakip = (lg2.argmax(1) == L.labels).float().mean().item()  # rakibin evaluate() ifadesi
        y = L.labels.cpu().numpy().astype(np.int64)
        p2 = torch.softmax(lg2, 1).cpu().numpy().astype(np.float64)
        p0 = torch.softmax(lg0, 1).cpu().numpy().astype(np.float64)
        del L, lg2, lg0
        if not kuru:
            torch.load = _gercek_load
        return y, p2, p0, acc_rakip, kaynak, dosya_sha

    # ---------------- seed döngüsü ----------------
    grup_bilgi = {"yontem": a.yontem, "kosul": a.kosul, "seedler": seedler, "kuru_val": kuru, "grup_dir": str(gd),
                  "surucu": str(Path(__file__).relative_to(WS)), "surucu_sha256": sha256(Path(__file__)),
                  "val_referans": ref, "baslangic": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomik_json(gd / "k5_grup.json", grup_bilgi)
    tamam, basarisiz, egitim_top, seed_kayit = [], [], 0.0, []
    for i, s in enumerate(seedler):
        rd = gd / f"s{s}"
        rd.mkdir(parents=True, exist_ok=False)  # aynı grup dizininde bir seed iki kez değerlendirilmez
        S["seed"] = s
        torch.load = TRUE_LOAD
        g0 = int(dyn_sayac["stats"]["unique_graphs"])
        t0 = time.time()
        try:
            cagri0, bag0 = C["cagri"], S["baglama"]
            rc = kos_seed(s, rd)
            if rc != 0:
                raise RuntimeError(f"yöntem koşucusu rc={rc}")
            assert C["cagri"] == cagri0 + 1, "rakip bu seed'de bir kez yüklenmeliydi"
            assert S["baglama"] == bag0 + 1, "seed yeniden bağlama tam bir kez olmalıydı"
            model = C["model"]
            m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            assert not any(k.startswith("test_") for k in m), "köprü test_ anahtarı yazmamalı"
            assert int(m["seed"]) == s
            n_girdi = forward_girdi()
            if n_girdi >= torch._dynamo.config.cache_size_limit:  # eager'a düşmüş olabilir → test'te DEĞERLENDİRME
                raise RuntimeError(f"forward dynamo önbellek girdisi {n_girdi} ≥ cache_size_limit — seed test'e sokulmadı")
            egitim_bitti = time.time()
            # ===== DEĞERLENDİRİCİ: test etiketi yalnız buradan sonra =====
            y, p2, p0, acc_rakip, kaynak, dosya_sha = test_degerlendir(model)
            pr2, pr0 = p2.argmax(1), p0.argmax(1)
            test_acc = float((pr2 == y).mean())
            assert abs(test_acc - acc_rakip) < 1e-6, (test_acc, acc_rakip)
            ek = {"test_acc": test_acc, "test_acc_notta": float((pr0 == y).mean()),
                  "test_ece_tta2": float(ha.ece(p2, y)), "test_n": int(len(y))}
            kacak = []
            for ad, (src, tgt) in ha.CIFTLER.items():
                x = float((pr2[y == src] == tgt).mean())
                ek[f"test_kacak_{ad}"] = x
                kacak.append(x)
            ek["test_kacak_ort5"] = float(np.mean(kacak))
            ek["test_eksi_val"] = test_acc - float(m["val_acc"])
            ek["val_fark_valref"] = float(m["val_acc"]) - ref["ort"]
            ek["val_z_valref"] = (float(m["val_acc"]) - ref["ort"]) / max(ref["std"], SIGMA_TABAN)
            ek["k5_seed_sira"] = i
            ek["k5_isinma_bu_seedde"] = int(S["bu_seedde_isinma"])
            ek["k5_dynamo_yeni_graf"] = int(dyn_sayac["stats"]["unique_graphs"]) - g0
            ek["k5_forward_onbellek_girdi"] = n_girdi
            ek["k5_test_degerlendirme_sn"] = round(time.time() - egitim_bitti, 2)
            ek["k5_seed_duvar_sn"] = round(time.time() - t0, 2)
            if kuru:
                ek["kuru_kosu_val_test_yerine"] = 1
            alt = m.pop("alt_grup", {})
            m["alt_grup"] = {**{f"val_{k}": v for k, v in alt.items()},
                             **{f"test_sinif_{c}": float((pr2[y == c] == c).mean()) for c in range(10)}}
            m.update(ek)
            sm = lambda p: p.astype(np.float16)  # noqa: E731
            np.savez_compressed(rd / "preds_test.npz", test_tta2=sm(p2), test_notta=sm(p0))
            b = json.loads((rd / "kosum_bilgi.json").read_text(encoding="utf-8"))
            b["k5"] = {"grup_dir": str(gd), "yontem": a.yontem, "seed_sira": i, "seedler": seedler,
                       "isinma_bu_seedde": int(S["bu_seedde_isinma"]), "isinma_sn_grup": S["isinma_sn"],
                       "seed_baglama": "ısınma adımından hemen sonra (her seed)", "test_kaynak": kaynak,
                       "test_pt_sha256": dosya_sha, "surucu_sha256": grup_bilgi["surucu_sha256"],
                       "rakip_yukleme_sayisi_surec": C["cagri"], "kuru_val": kuru,
                       "derleme": "süreçte tek model örneği; model.compile() yalnız ilk seed'de",
                       "F_vekili_onbellek": sorted(_Fv)}
            atomik_json(rd / "kosum_bilgi.json", b)
            atomik_json(rd / "metrics.json", m)
            atomik_json(rd / "K5_TAMAM.json", {"seed": s, "metrics_sha256": sha256(rd / "metrics.json"),
                                               "zaman": time.strftime("%Y-%m-%dT%H:%M:%S"), "kuru_val": kuru})
            tamam.append(s)
            egitim_top += float(m.get("egitim_sure_sn", 0.0))
            seed_kayit.append({"seed": s, "val_acc": m["val_acc"], "test_acc": test_acc,
                               "duvar_sn": ek["k5_seed_duvar_sn"], "dynamo_yeni_graf": ek["k5_dynamo_yeni_graf"]})
            print(f"[k5] {a.yontem}-{a.kosul} s{s}: val_acc={m['val_acc']:.4f} test_acc={test_acc:.4f} "
                  f"(notta {ek['test_acc_notta']:.4f}) val_z={ek['val_z_valref']:+.2f} isinma={ek['k5_isinma_bu_seedde']} "
                  f"yeni_graf={ek['k5_dynamo_yeni_graf']} fwd_girdi={n_girdi} duvar={ek['k5_seed_duvar_sn']}s"
                  + ("  [KURU: test=val5k]" if kuru else ""), flush=True)
        except (Exception, SystemExit) as e:  # köprü/varyant hata yolları SystemExit da kullanır
            basarisiz.append(s)
            (rd / "K5_HATA.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"[k5] HATA {a.yontem}-{a.kosul} s{s}: {e!r} — sonraki seed'e geçiliyor", flush=True)
        finally:
            torch.load = TRUE_LOAD
            gc.collect()
            torch.cuda.empty_cache()
    dur.set()
    S["seed"] = None
    gm = {"k5_grup_seed_istenen": len(seedler), "k5_grup_seed_tamam": len(tamam),
          "k5_grup_seed_basarisiz": len(basarisiz), "k5_isinma_sn": S["isinma_sn"],
          "k5_grup_duvar_sn": round(time.time() - t_grup, 2), "egitim_sure_sn": round(egitim_top, 3),
          "k5_rakip_yukleme": C["cagri"], "cihaz": cihaz}
    if kuru:
        gm["kuru_kosu_val_test_yerine"] = 1
    grup_bilgi.update({"tamam": tamam, "basarisiz": basarisiz, "seed_ozet": seed_kayit,
                       "bitis": time.strftime("%Y-%m-%dT%H:%M:%S"), "makine": platform.node()})
    atomik_json(gd / "k5_grup.json", grup_bilgi)
    atomik_json(gd / "metrics.json", gm)
    print(f"[k5] GRUP {a.yontem}-{a.kosul}: tamam={tamam} basarisiz={basarisiz} duvar={gm['k5_grup_duvar_sn']}s "
          f"isinma={S['isinma_sn']}s", flush=True)
    return 0 if not basarisiz else 1


if __name__ == "__main__":
    sys.exit(main())
