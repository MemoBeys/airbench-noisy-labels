#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E01 — epoch taraması (hipotezler/E01.md; ÖLÇÜM kartı, makale için sonradan eklendi —.
Ebeveyn: baseline-<kosul> (aynı seed; 8 epoch noktası). Tek fark: rakipteki
    total_train_steps = ceil(8 * len(train_loader))          (airbench94_muon.py:352)
literal'i gerçek koşumda E epoch olur. LR çizelgesi (1 - step/total_train_steps) ve epoch döngüsü
(ceil(total_train_steps/len)) rakipte kendiliğinden ölçeklenir. whiten-bias süresi (:353, 3 epoch) değişmez.
Isınma (rastgele etiketli derleme ısınması) ebeveynle aynı 8 epoch'ta kalır → gerçek koşumun başındaki CUDA RNG durumu
ebeveynle aynı.

Yöntem: rakip diskte DEĞİŞMEZ. Ortak sarmalayıcı (kopru_sarmal.kos) köprünün runpy.run_path çağrısını kendi kabuğuyla
yakalar; o kabuk `runpy.run_path`'i (bu süreçte) çağırır. Burada `runpy.run_path` yerine, Python 3.10 runpy'nin dosya
dalıyla aynı işi yapan bir işlev konur: kaynak okunur, hedef dizi TAM BİR KEZ geçiyor mu assert edilir, E≠8 ise yalnız
o dizi değiştirilir, aynı dosya adıyla derlenir, runpy._run_module_code ile çalıştırılır. E=8'de metin dokunulmadan
derlenir (birebirlik: varyantlar/e01-epoch/birebirlik.py).

  python varyantlar/e01-epoch/kos.py --epoch 16 --kosul sym40 --seed 0 --run-dir {RUN_DIR}
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ortak"))
import kopru_sarmal as KS  # noqa: E402  (PYTORCH_CUDA_ALLOC_CONF'u torch'tan önce ayarlar)

import runpy  # noqa: E402

RAKIP = KS.WS / "rakip" / "airbench" / "airbench94_muon.py"
HEDEF = b"total_train_steps = ceil(8 * len(train_loader))"
ADIM_PER_EPOCH = 22  # train45k, batch 2000, drop_last (45000 // 2000)
EPOCHLAR = (8, 16, 32)


def yeni_dizi(E: int) -> bytes:
    return f'total_train_steps = ceil((8 if run == "warmup" else {E}) * len(train_loader))'.encode()


def kaynak_hazirla(E: int, path=RAKIP):
    """(derlenecek kaynak baytları, bilgi). E=8 → dosyanın kendisi (bayt-bayt)."""
    ham = Path(path).read_bytes()
    n = ham.count(HEDEF)
    assert n == 1, f"hedef dizi rakip kaynağında {n} kez geçiyor (tam 1 bekleniyor): {HEDEF!r}"
    if E == 8:
        src = ham
    else:
        src = ham.replace(HEDEF, yeni_dizi(E), 1)
        assert src.count(yeni_dizi(E)) == 1 and src.count(HEDEF) == 0
    bilgi = {"e01_epoch": E, "e01_literal_eslesme": n, "e01_kaynak_ozdes": int(src == ham),
             "e01_hedef_dizi": HEDEF.decode(), "e01_yeni_dizi": (HEDEF if E == 8 else yeni_dizi(E)).decode(),
             "e01_disk_sha256": hashlib.sha256(ham).hexdigest(), "e01_derlenen_sha256": hashlib.sha256(src).hexdigest()}
    return src, bilgi


def derle(src: bytes, path=RAKIP):
    # runpy._get_code_from_file ile aynı: compile(<bayt>, fname, 'exec'); fname = run_path'e verilen yol (str)
    return compile(src, str(path), "exec")


def run_path_yap(E: int, kayit: dict):
    orijinal = runpy.run_path

    def run_path(path_name, init_globals=None, run_name=None):
        assert Path(path_name).resolve() == RAKIP.resolve(), f"beklenmeyen run_path hedefi: {path_name}"
        if run_name is None:
            run_name = "<run_path>"
        src, bilgi = kaynak_hazirla(E, path_name)
        code = derle(src, path_name)
        kayit.update(bilgi)
        kayit["cagri"] = kayit.get("cagri", 0) + 1
        return runpy._run_module_code(code, init_globals, run_name, pkg_name=run_name.rpartition(".")[0],
                                      script_name=path_name)
    run_path.orijinal = orijinal
    return run_path


def main(argv=None):
    import argparse
    argv = list(argv if argv is not None else sys.argv[1:])
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--epoch", type=int, required=True, choices=EPOCHLAR)
    on, kalan = ap.parse_known_args(argv)
    E = on.epoch
    kayit = {}
    runpy.run_path = run_path_yap(E, kayit)  # yalnız bu süreçte; kopru_sarmal.kos içindeki _runpy.run_path buraya düşer

    def son_islem(rd, kosul, seed, **_):
        import json
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        adim, ep = int(m["adim_sayisi"]), int(m["epoch_sayisi"])
        assert kayit.get("cagri") == 1, f"rakip {kayit.get('cagri')} kez yüklendi"
        dogru_boyut = int(adim == ADIM_PER_EPOCH * E and ep == E)
        assert dogru_boyut, f"adim_sayisi={adim}, epoch_sayisi={ep}; beklenen {ADIM_PER_EPOCH * E} / {E} (DUR, kart eşik 4)"
        metr = {"e01_epoch": E, "e01_literal_eslesme": kayit["e01_literal_eslesme"],
                "e01_kaynak_ozdes": kayit["e01_kaynak_ozdes"],
                "degisiklik_devrede": int(E != 8 and dogru_boyut and kayit["e01_kaynak_ozdes"] == 0)}
        bilgi = {k: v for k, v in kayit.items() if k != "cagri"}
        bilgi["degisiklik"] = (f"rakip :352 literal 8 → {E} (gerçek koşum; ısınma 8 epoch), kaynak metin bellekte "
                               "değiştirilip derlendi, disk değişmedi" if E != 8 else "E=8: kaynak bayt-bayt aynı (kontrol)")
        return metr, bilgi

    return KS.kos(kalan, f"e01-epoch{E}", son_islem=son_islem)


if __name__ == "__main__":
    sys.exit(main())
