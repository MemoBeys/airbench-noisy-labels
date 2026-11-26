#!/usr/bin/env python3
"""Kanıt defteri üreticisi — hizli-egitim-gurultulu-etiket (Faz 2).

Kaynak: standart deney workspace'i.
  - Koşum düzeyi: WS/runs/<ts>_<varyant>_s<seed>/{.done (rc=0 şart), metrics.json, egri.json}
  - Toplu tablolar: WS/sonuclar/{ana-sonuc, ablasyon, maliyet, val-test-tutarlilik, test-sinif-kirilim, hata-kirilim}.csv
  - Literatür: WS/notlar/literatur-cipa.md (kaynak: literatur)
İstatistikler koşumlardan YENİDEN hesaplanır (scripts/karar_k5.py ile aynı formüller) ve sonuclar/ana-sonuc.csv ile
çapraz doğrulanır (uyuşmazlık = assert hatası). Test sayıları yalnız *-test koşumlarından gelir.
E01 (epoch taraması, val-only, test açıldıktan sonra) §4b'de ayrıca okunur ve WS/sonuclar/e01-ozet.csv yazılır.
Nitel panel (F6) popülasyon sayıları §4c'de NIT-* olarak; karolar figures/tiles/nitel/.

Çalıştır: WS/env/.venv/bin/python evidence/scripts/build_evidence.py   (CPU, ~1 dk; §4d torch ister)
Çıktı:    evidence/evidence.json
"""
import csv, glob, hashlib, json, os, re, sys
from datetime import datetime
import numpy as np
from scipy import stats

M = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # paper_analysis/
WS = os.environ.get("DENEY_WS", os.path.join(os.path.dirname(M), "ws"))
S = f"{WS}/sonuclar"
OUT = f"{M}/evidence/evidence.json"

KOS = ["sym0", "sym20", "sym40", "asym20", "asym40"]
GOK = ["sym20", "sym40", "asym20", "asym40"]
SEED = [0, 1, 2, 3, 4]
KISA = {"baseline": "baseline", "h01-ls0": "H01", "h02-relabel": "H02", "h03-fwdT": "H03",
        "h04-cleanlab": "H04", "h05-softrelabel": "H05"}
UZUN = {v: k for k, v in KISA.items()}
VARYANT_RE = re.compile(r"^(baseline|h01-ls0|h02-relabel|h03-fwdT|h04-cleanlab|h05-softrelabel)-"
                        r"(sym0|sym10|sym20|sym40|asym20|asym40)(-test)?$")
VERI = {"val": "CIFAR-10 val5k (temiz etiket, TTA2)", "test": "CIFAR-10 test10k (resmi, TTA2, bir kez)",
        "train": "CIFAR-10 train45k (gürültülü)", "rep": "CIFAR-10 resmi 50k→test10k (TTA2)"}

kayitlar = []
_ids = set()


def rel(p):
    return p.replace(WS, "WS")


def ekle(**k):
    assert k["id"] not in _ids, k["id"]
    _ids.add(k["id"])
    base = dict(kaynak="yazilim", atif=None, durum="gecerli")
    base.update(k)
    kayitlar.append(base)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ 1. koşumlar
runs = {}      # (kume, yontem, kosul, seed) -> dict(dir, m)
rep = {}
atlanan = 0
for d in sorted(glob.glob(f"{WS}/runs/*_s*")):
    b = os.path.basename(d)
    mm = re.match(r"^\d{8}-\d{6}_(.+)_s(\d+)$", b)
    if not mm or not os.path.isdir(d):
        continue
    var, seed = mm.group(1), int(mm.group(2))
    dn = f"{d}/.done"
    if not os.path.exists(dn) or not os.path.exists(f"{d}/metrics.json"):
        atlanan += 1
        continue
    done = json.load(open(dn))
    if done.get("rc") != 0:
        atlanan += 1
        continue
    m = json.load(open(f"{d}/metrics.json"))
    if var == "baseline-rep":
        rep[seed] = dict(dir=d, m=m)
        continue
    v = VARYANT_RE.match(var)
    if not v:
        continue                   # duman-, onucus-, grup-, (gelecekte) e01- vb.
    y, k, t = KISA[v.group(1)], v.group(2), bool(v.group(3))
    key = ("test" if t else "val", y, k, seed)
    assert key not in runs, f"çift koşum: {key} {d} {runs[key]['dir']}"
    runs[key] = dict(dir=d, m=m, run_id=b)


def R(kume, y, k, s):
    return runs[(kume, y, k, s)]


def seeds(kume, y, k, karar=True):
    ss = sorted(s for (a, b, c, s) in runs if (a, b, c) == (kume, y, k))
    return [s for s in ss if s in SEED] if karar else ss


# ---------------- per-run kayıtlar
def run_kaydi(kume, y, k, s, anahtar, metrik=None, birim="kesir", deger=None, konum=None):
    r = R(kume, y, k, s)
    if deger is None:
        deger = r["m"][anahtar] if "." not in anahtar else r["m"][anahtar.split(".")[0]][anahtar.split(".")[1]]
    ekle(id=f"R-{kume.upper()}-{y}-{k}-s{s}-{anahtar}", tur="kosum", metrik=metrik or anahtar, yontem=y,
         veri_seti=VERI["train" if anahtar.startswith(("train_", "relabel_", "cl_", "n_kalan", "kalan_", "adim"))
                        else kume], kume=kume, kosul=k, seed=s, seed_ozeti=f"s{s}", deger=deger, birim=birim,
         kaynak_dosya=rel(r["dir"]) + "/metrics.json", kaynak_satir=f"anahtar {konum or anahtar}",
         run_id=r["run_id"])


VAL_EK = {"H02": ["relabel_degisen_oran", "relabel_gercek_gurultu_orani", "train_noisy_gercek_gurultu_orani"],
          "H04": ["cl_bayrak_sayisi", "cl_bayrak_orani", "cl_precision", "cl_recall", "n_kalan",
                  "kalan_gercek_gurultu_orani", "atilan_gercek_gurultulu_sayisi", "atilan_dogru_etiketli_sayisi",
                  "adim_sayisi", "toplam_algoritmik_egitim_sn"]}
for (kume, y, k, s), r in sorted(runs.items()):
    m = r["m"]
    if kume == "val":
        for a in ["val_acc", "val_noisy_acc", "train_fit_noisy", "train_fit_true_on_noisy", "train_acc_clean_subset",
                  "egitim_sure_sn", "adim_sayisi"] + VAL_EK.get(y, []) + (["ece_val_tta2"] if "ece_val_tta2" in m else []):
            if a in m and m[a] is not None and not (a == "adim_sayisi" and y == "H04"):
                run_kaydi(kume, y, k, s, a, birim="s" if a.endswith("_sn") else ("adet" if a.startswith(("n_", "adim", "cl_bayrak_sayisi", "atilan_")) else "kesir"))
        for c in range(10):
            run_kaydi(kume, y, k, s, f"alt_grup.sinif_{c}", metrik=f"val_sinif_{c}_acc")
    else:
        for a in ["test_acc", "test_acc_notta", "test_ece_tta2", "test_kacak_ort5", "test_kacak_truck>automobile",
                  "test_kacak_bird>airplane", "test_kacak_deer>horse", "test_kacak_cat>dog", "test_kacak_dog>cat",
                  "val_acc"]:
            run_kaydi(kume, y, k, s, a, metrik=("testmodel_val_acc" if a == "val_acc" else a))
        for c in range(10):
            run_kaydi(kume, y, k, s, f"alt_grup.test_sinif_{c}", metrik=f"test_sinif_{c}_acc")
for s, r in sorted(rep.items()):
    for a in ["rep_acc", "rep_acc_notta"]:
        ekle(id=f"R-REP-baseline-s{s}-{a}", tur="kosum", metrik=a, yontem="airbench94_muon (değiştirilmemiş)",
             veri_seti=VERI["rep"], kume="rep", kosul="temiz 50k", seed=s, seed_ozeti=f"s{s}", deger=r["m"][a],
             birim="kesir", kaynak_dosya=rel(r["dir"]) + "/metrics.json", kaynak_satir=f"anahtar {a}",
             run_id=os.path.basename(r["dir"]))

# ------------------------------------------------------------------ 2. özetler + istatistik
def acc(kume, y, k, karar=True, anahtar=None):
    an = anahtar or ("val_acc" if kume == "val" else "test_acc")
    return {s: R(kume, y, k, s)["m"][an] for s in seeds(kume, y, k, karar)}


def go(kume, y):
    d = {k: acc(kume, y, k) for k in GOK}
    return {s: float(np.mean([d[k][s] for k in GOK])) for s in SEED if all(s in d[k] for k in GOK)}


def arr(dd, sd=None):
    sd = sd or sorted(dd)
    return np.array([dd[s] for s in sd])


def kiyas(a, b):
    sd = sorted(set(a) & set(b))
    x, yv = arr(a, sd), arr(b, sd)
    d = (yv - x) * 100
    n = len(d)
    pe = float(stats.ttest_rel(yv, x).pvalue)
    pw = float(stats.ttest_ind(arr(b), arr(a), equal_var=False).pvalue)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return dict(n=n, d=float(d.mean()), d_std=float(d.std(ddof=1)), ga=(float(d.mean() - h), float(d.mean() + h)),
                pe=pe, pw=pw, ust=int((d > 0).sum()))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def boot(a, b, B=20000, rs=0):
    sd = sorted(set(a) & set(b))
    d = (arr(b, sd) - arr(a, sd)) * 100
    r = np.random.default_rng(rs)
    return np.percentile(d[r.integers(0, len(d), (B, len(d)))].mean(1), [2.5, 97.5])


def _tam_alanlar(v):
    """Tablo biçimlemesi için yuvarlanmamış özet (half-up tek adımda uygulanır; 4 ondalıklı alanlardan yeniden yuvarlama
    çift yuvarlamaya yol açar, ör. SE 0.11496→0.1150→0.12)."""
    v = np.asarray(v, float)
    return dict(ort_tam=float(v.mean()), std_tam=float(v.std(ddof=1)) if len(v) > 1 else None,
                seed_degerleri_tam=[float(x) for x in v])


def ozet_kaydi(kume, y, k, dd, metrik, src_note, birim="%", olcek=100, ek=None):
    v = arr(dd) * olcek
    rid = f"A-{kume.upper()}-{y}-{k}-{metrik}"
    ekle(id=rid, tur="ozet", metrik=metrik, yontem=y, veri_seti=VERI.get(kume, kume), kume=kume, kosul=k,
         seed_ozeti=f"s{','.join(map(str, sorted(dd)))} (n={len(v)})", n=len(v), deger=round(float(v.mean()), 4),
         ort=round(float(v.mean()), 4), std=round(float(v.std(ddof=1)), 4) if len(v) > 1 else None, birim=birim,
         seed_degerleri=[round(float(x), 4) for x in v], **_tam_alanlar(v), kaynak_dosya="WS/runs/*/metrics.json (bkz. turetim)",
         kaynak_satir=src_note, turetim=f"ortalama ± std(ddof=1) {len(v)} seed; kayıtlar R-{kume.upper()}-{y}-{k}-s*",
         **(ek or {}))
    return rid


# ana-sonuc.csv satır indeksi (çapraz doğrulama + kaynak satırı)
AS = list(csv.DictReader(open(f"{S}/ana-sonuc.csv")))
def as_satir(kume, ref, y, k):
    for i, r in enumerate(AS):
        if (r["kume"], r["ref"], r["yontem"], r["kosul"]) == (kume, ref, y, k):
            return i + 2, r
    return None, None


capraz = []
for kume in ("val", "test"):
    for y in ["baseline", "H02", "H04"]:
        for k in KOS:
            ozet_kaydi(kume, y, k, acc(kume, y, k), "acc", f"anahtar {'val_acc' if kume=='val' else 'test_acc'}")
        ozet_kaydi(kume, y, "GO", go(kume, y), "acc", "GO = 4 gürültülü koşulun seed-başı ortalaması")
    for a, b in (("baseline", "H02"), ("baseline", "H04"), ("H02", "H04")):
        res = {k: kiyas(acc(kume, a, k), acc(kume, b, k)) for k in KOS}
        res["GO"] = kiyas(go(kume, a), go(kume, b))
        he, hw = holm([res[k]["pe"] for k in KOS]), holm([res[k]["pw"] for k in KOS])
        for i, k in enumerate(KOS + ["GO"]):
            r = res[k]
            bt = boot(go(kume, a), go(kume, b)) if k == "GO" else (None, None)
            satir, csvr = as_satir(kume, a, b, k)
            # çapraz doğrulama
            for f_, v_ in (("delta_puan", r["d"]), ("p_es", r["pe"]), ("p_W", r["pw"])):
                c = float(csvr[f_])
                ok = abs(c - v_) <= (1e-3 if f_ == "delta_puan" else max(1e-9, 1e-6 * abs(c)))
                assert ok, (kume, a, b, k, f_, c, v_)
            capraz.append(f"ana-sonuc.csv satır {satir}: OK")
            ekle(id=f"C-{kume.upper()}-{b}v{a}-{k}", tur="kiyas", metrik="delta_acc", yontem=b, referans=a,
                 veri_seti=VERI[kume], kume=kume, kosul=k, n=r["n"], seed_ozeti=f"s0-4 (n={r['n']}, eşleştirilmiş)",
                 deger=round(r["d"], 3), deger_tam=float(r["d"]), birim="puan", delta_std=round(r["d_std"], 3),
                 ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)],
                 boot95=[round(float(bt[0]), 3), round(float(bt[1]), 3)] if k == "GO" else None,
                 p_es=r["pe"], p_W=r["pw"],
                 p_es_holm5=float(he[i]) if i < 5 else None, p_W_holm5=float(hw[i]) if i < 5 else None,
                 anlamli=bool((he[i] < .05 and hw[i] < .05) if i < 5 else (r["pe"] < .05 and r["pw"] < .05)),
                 ust_seed=r["ust"], kaynak_dosya="WS/sonuclar/ana-sonuc.csv", kaynak_satir=f"satır {satir}",
                 turetim="Δ = yöntem − referans (puan); eşleştirilmiş t + Welch t; Holm-5 koşul ailesi (GO hariç); "
                         "GO bootstrap 20k (rs=0). Koşumlardan yeniden hesaplandı, CSV ile eşleşti.")
# sym0 n=10 (D01)
b10, h10 = acc("val", "baseline", "sym0", karar=False), acc("val", "H02", "sym0", karar=False)
r10 = kiyas(b10, h10)
satir, csvr = as_satir("val_n10", "baseline", "H02", "sym0")
assert abs(float(csvr["delta_puan"]) - r10["d"]) < 1e-3
ekle(id="C-VAL10-H02vbaseline-sym0", tur="kiyas", metrik="delta_acc", yontem="H02", referans="baseline",
     veri_seti=VERI["val"], kume="val", kosul="sym0", n=r10["n"], seed_ozeti="s0-9 (n=10, D01)",
     deger=round(r10["d"], 3), deger_tam=float(r10["d"]), birim="puan", delta_std=round(r10["d_std"], 3),
     ga95=[round(r10["ga"][0], 3), round(r10["ga"][1], 3)], p_es=r10["pe"], p_W=r10["pw"],
     anlamli=bool(r10["pe"] < .05 and r10["pw"] < .05), ust_seed=r10["ust"],
     kaynak_dosya="WS/sonuclar/ana-sonuc.csv", kaynak_satir=f"satır {satir}", turetim="D01 ek seed 5-9 dahil")
ozet_kaydi("val", "baseline", "sym0n10", b10, "acc", "anahtar val_acc, s0-9")
ozet_kaydi("val", "H02", "sym0n10", h10, "acc", "anahtar val_acc, s0-9")

# baseline sym10 (yalnız baseline, val)
ozet_kaydi("val", "baseline", "sym10", acc("val", "baseline", "sym10"), "acc", "anahtar val_acc")

# başarısız kartlar: val özetleri + kıyas (karar_k5 formülleri; Holm yok — tek geçit kıyası)
for y, ks in (("H01", KOS), ("H03", ["asym40"]), ("H05", ["sym0", "sym40"])):
    for k in ks:
        ozet_kaydi("val", y, k, acc("val", y, k), "acc", "anahtar val_acc")
        r = kiyas(acc("val", "baseline", k), acc("val", y, k))
        ekle(id=f"C-VAL-{y}vbaseline-{k}", tur="kiyas", metrik="delta_acc", yontem=y, referans="baseline",
             veri_seti=VERI["val"], kume="val", kosul=k, n=r["n"], seed_ozeti="s0-4 (n=5)", deger=round(r["d"], 3), deger_tam=float(r["d"]),
             birim="puan", delta_std=round(r["d_std"], 3), ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)],
             p_es=r["pe"], p_W=r["pw"], anlamli=bool(r["pe"] < .05 and r["pw"] < .05), ust_seed=r["ust"],
             kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
             turetim="eşleştirilmiş + Welch t; çapraz: sonuclar/ablasyon.csv kosul_bazli_val")
r = kiyas(go("val", "baseline"), go("val", "H01"))
ozet_kaydi("val", "H01", "GO", go("val", "H01"), "acc", "GO")
ekle(id="C-VAL-H01vbaseline-GO", tur="kiyas", metrik="delta_acc", yontem="H01", referans="baseline",
     veri_seti=VERI["val"], kume="val", kosul="GO", n=r["n"], seed_ozeti="s0-4 (n=5)", deger=round(r["d"], 3), deger_tam=float(r["d"]),
     birim="puan", delta_std=round(r["d_std"], 3), ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)],
     p_es=r["pe"], p_W=r["pw"], anlamli=bool(r["pe"] < .05 and r["pw"] < .05), ust_seed=r["ust"],
     kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc", turetim="GO kıyası")
# H01 ΔGap = ort_s[(GO_LS0 − sym0_LS0) − (GO_eb − sym0_eb)]
gL, gB = go("val", "H01"), go("val", "baseline")
s0L, s0B = acc("val", "H01", "sym0"), acc("val", "baseline", "sym0")
dg = {s: ((gL[s] - s0L[s]) - (gB[s] - s0B[s])) * 100 for s in SEED}
gapL = {s: (gL[s] - s0L[s]) for s in SEED}; gapB = {s: (gB[s] - s0B[s]) for s in SEED}
dgv = arr(dg)
ekle(id="C-VAL-H01vbaseline-dGap", tur="kiyas", metrik="delta_gap", yontem="H01", referans="baseline",
     veri_seti=VERI["val"], kume="val", kosul="GO−sym0", n=5, seed_ozeti="s0-4", deger=round(float(dgv.mean()), 3), deger_tam=float(dgv.mean()),
     birim="puan", delta_std=round(float(dgv.std(ddof=1)), 3),
     p_es=float(stats.ttest_rel(arr(gapL), arr(gapB)).pvalue),
     p_W=float(stats.ttest_ind(arr(gapL), arr(gapB), equal_var=False).pvalue),
     kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
     turetim="ΔGap = ort_s[(GO_H01−sym0_H01)−(GO_base−sym0_base)] (tahlil-tur1.md:51); çapraz ablasyon.csv tani")
# H05 vs H02 (yumuşak vs sert; sym0, sym40)
for k in ["sym0", "sym40"]:
    r = kiyas(acc("val", "H02", k), acc("val", "H05", k))
    ekle(id=f"C-VAL-H05vH02-{k}", tur="kiyas", metrik="delta_acc", yontem="H05", referans="H02",
         veri_seti=VERI["val"], kume="val", kosul=k, n=r["n"], seed_ozeti="s0-4", deger=round(r["d"], 3), deger_tam=float(r["d"]),
         birim="puan", delta_std=round(r["d_std"], 3), ga95=[round(r["ga"][0], 3), round(r["ga"][1], 3)],
         p_es=r["pe"], p_W=r["pw"], anlamli=bool(r["pe"] < .05 and r["pw"] < .05), ust_seed=r["ust"],
         kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc", turetim="eşleştirilmiş + Welch t")
# H03 asym40 dog sınıfı (teşhis)
for y in ["baseline", "H03"]:
    ozet_kaydi("val", y, "asym40", {s: R("val", y, "asym40", s)["m"]["alt_grup"]["sinif_5"] for s in SEED},
               "val_sinif_5_dog_acc", "anahtar alt_grup.sinif_5")

# ezber / temiz alt küme / ECE (val koşumları)
for y in ["baseline", "H01", "H02", "H04"]:
    for k in (["sym10"] if y == "baseline" else []) + GOK:
        for an in ["train_fit_noisy", "train_fit_true_on_noisy"]:
            ozet_kaydi("val", y, k, acc("val", y, k, anahtar=an), an, f"anahtar {an}")
    if y == "baseline":
        for k in ["sym0", "sym10"] + GOK:
            ozet_kaydi("val", y, k, acc("val", y, k, anahtar="train_acc_clean_subset"), "train_acc_clean_subset",
                       "anahtar train_acc_clean_subset")

# val ECE: baseline metrics.json'da yok → leaderboard-birlesik.csv (manifest belirsizlik 8); varyantlar metrics.json
LB = list(csv.DictReader(open(f"{S}/leaderboard-birlesik.csv")))
for k in KOS:
    sat = [(i + 2, r) for i, r in enumerate(LB) if r["varyant"] == "baseline" and r["kosul"] == k
           and r["karar_kumesi"] == "karar(s0-4)"]
    dd = {int(r["seed"]): float(r["ece_val_tta2"]) for _, r in sat}
    assert sorted(dd) == SEED, (k, dd)
    v = arr(dd)
    ekle(id=f"A-VAL-baseline-{k}-ece_val_tta2", tur="ozet", metrik="ece_val_tta2", yontem="baseline",
         veri_seti=VERI["val"], kume="val", kosul=k, seed_ozeti="s0-4 (n=5)", n=5, deger=round(float(v.mean()), 4),
         ort=round(float(v.mean()), 4), std=round(float(v.std(ddof=1)), 4), birim="kesir",
         kaynak_dosya="WS/sonuclar/leaderboard-birlesik.csv",
         kaynak_satir="satır " + ",".join(str(i) for i, _ in sat) + ", sütun ece_val_tta2")
for y in ["H01", "H02", "H04"]:
    for k in KOS:
        dd = acc("val", y, k, anahtar="ece_val_tta2"); v = arr(dd)
        ekle(id=f"A-VAL-{y}-{k}-ece_val_tta2", tur="ozet", metrik="ece_val_tta2", yontem=y, veri_seti=VERI["val"],
             kume="val", kosul=k, seed_ozeti="s0-4 (n=5)", n=5, deger=round(float(v.mean()), 4),
             ort=round(float(v.mean()), 4), std=round(float(v.std(ddof=1)), 4), birim="kesir",
             kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar ece_val_tta2")

# erken durdurma kehaneti — egri.json'dan (8 epoch, TTA'sız temiz-val)
ED = {}
for k in ["sym0", "sym10"] + GOK:
    bas, nsec = {}, {}
    for s in SEED:
        e = json.load(open(R("val", "baseline", k, s)["dir"] + "/egri.json"))
        tv = np.array([x["val_acc_notta"] for x in e]); nv = np.array([x["val_noisy_acc_notta"] for x in e])
        bas[s] = float(tv.max() - tv[-1]); nsec[s] = float(tv[int(np.argmax(nv))] - tv[-1])
    ED[k] = (bas, nsec)
    ozet_kaydi("val", "baseline", k, bas, "erken_durdurma_kehanet_basligi", "egri.json val_acc_notta: max−son",
               birim="puan")
    ozet_kaydi("val", "baseline", k, nsec, "gurultulu_val_secim_farki",
               "egri.json: temiz-val[argmax gürültülü-val] − son", birim="puan")
    # çapraz doğrulama hata-kirilim.csv
HK = list(csv.DictReader(open(f"{S}/hata-kirilim.csv")))
for k, (bas, _) in ED.items():
    hk = [float(r["deger"]) for r in HK if r["kosul"] == k and r["olcu"] == "erken_durdurma_kehanet_bas"]
    if hk:
        assert abs(np.mean(hk) - np.mean(list(bas.values()))) < 1e-6, (k, hk, bas)
        capraz.append(f"hata-kirilim.csv erken_durdurma_kehanet_bas {k}: OK")

# epoch-içi eğri (F4b): sym40 ve asym40, baseline vs H02 (val koşumları)
for y in ["baseline", "H02"]:
    for k in ["sym40", "asym40"]:
        for s in SEED:
            p_ = R("val", y, k, s)["dir"] + "/egri.json"
            for j, e in enumerate(json.load(open(p_))):
                ekle(id=f"E-{y}-{k}-s{s}-ep{e['epoch']}", tur="egri", metrik="val_acc_notta", yontem=y,
                     veri_seti="CIFAR-10 val5k (temiz, TTA'sız)", kume="val", kosul=k, seed=s, seed_ozeti=f"s{s}",
                     epoch=e["epoch"], adim=e["adim"], deger=e["val_acc_notta"], birim="kesir",
                     kaynak_dosya=rel(p_), kaynak_satir=f"liste öğesi {j} (epoch {e['epoch']}), anahtar val_acc_notta")

# T4 muhasebe özetleri (val koşumları, karar kümesi)
for k in KOS:
    for an in VAL_EK["H02"]:
        ozet_kaydi("val", "H02", k, acc("val", "H02", k, anahtar=an), an, f"anahtar {an}")
    for an in ["cl_bayrak_sayisi", "n_kalan", "atilan_gercek_gurultulu_sayisi", "atilan_dogru_etiketli_sayisi",
               "adim_sayisi", "toplam_algoritmik_egitim_sn"]:
        ozet_kaydi("val", "H04", k, acc("val", "H04", k, anahtar=an), an, f"anahtar {an}",
                   birim="s" if an.endswith("_sn") else "adet", olcek=1)
    for an in ["cl_bayrak_orani", "kalan_gercek_gurultu_orani"] + ([] if k == "sym0" else ["cl_precision", "cl_recall"]):
        ozet_kaydi("val", "H04", k, acc("val", "H04", k, anahtar=an), an, f"anahtar {an}")
    ozet_kaydi("val", "baseline", k, {s: R("val", "baseline", k, s)["m"]["n_gurultulu_train"] /
                                     R("val", "baseline", k, s)["m"]["n_train"] for s in SEED},
               "egitim_gercek_gurultu_orani", "n_gurultulu_train / n_train")
    ozet_kaydi("val", "baseline", k, acc("val", "baseline", k, anahtar="egitim_sure_sn"), "egitim_sure_sn",
               "anahtar egitim_sure_sn", birim="s", olcek=1)

# test: sınıf ve kaçak özetleri (asym40 ve diğerleri) + test ECE
for y in ["baseline", "H02", "H04"]:
    for k in KOS:
        for c in range(10):
            ozet_kaydi("test", y, k, {s: R("test", y, k, s)["m"]["alt_grup"][f"test_sinif_{c}"] for s in SEED},
                       f"test_sinif_{c}_acc", f"anahtar alt_grup.test_sinif_{c}")
        for an in ["test_kacak_truck>automobile", "test_kacak_bird>airplane", "test_kacak_deer>horse",
                   "test_kacak_cat>dog", "test_kacak_dog>cat", "test_kacak_ort5", "test_ece_tta2"]:
            ozet_kaydi("test", y, k, acc("test", y, k, anahtar=an), an, f"anahtar {an}")
TSK = list(csv.DictReader(open(f"{S}/test-sinif-kirilim.csv")))
SINIF = {2: "bird", 3: "cat", 4: "deer", 5: "dog", 9: "truck"}
for i, r in enumerate(TSK):
    mm = re.match(r"sınıf (\d) ", r["olcu"])
    if mm:
        c = int(mm.group(1))
        for y in ["baseline", "H02", "H04"]:
            v = np.mean([R("test", y, r["kosul"], s)["m"]["alt_grup"][f"test_sinif_{c}"] for s in SEED])
            assert abs(v - float(r[y])) < 6e-5, (r, y, v)
        capraz.append(f"test-sinif-kirilim.csv satır {i+2}: OK")

# ------------------------------------------------------------------ 3. CSV kaynaklı kayıtlar
MAL = list(csv.DictReader(open(f"{S}/maliyet.csv")))
for i, r in enumerate(MAL):
    for f_, b_ in (("kat", "×"), ("toplam_alg_egitim_sn", "s"), ("son_egitim_sn", "s"), ("adim", "adet")):
        ekle(id=f"MAL-{r['yontem']}-{r['kosul']}-{f_}", tur="csv", metrik=f"maliyet_{f_}", yontem=r["yontem"],
             veri_seti="CIFAR-10 train45k", kume="val", kosul=r["kosul"], seed_ozeti="s0-4 ort", deger=float(r[f_]),
             birim=b_, kaynak_dosya="WS/sonuclar/maliyet.csv", kaynak_satir=f"satır {i+2}, sütun {f_}")
for y in ["H02", "H04"]:
    v = [float(r["kat"]) for r in MAL if r["yontem"] == y and r["kosul"] in GOK]
    ekle(id=f"MAL-{y}-GO-kat", tur="turetilmis", metrik="maliyet_kat_GO_ort", yontem=y, veri_seti="CIFAR-10 train45k",
         kume="val", kosul="GO", seed_ozeti="4 koşul ort", deger=round(float(np.mean(v)), 3), birim="×",
         aralik=[min(v), max(v)], kaynak_dosya="WS/sonuclar/maliyet.csv",
         kaynak_satir="sütun kat, 4 GO koşulu", turetim=f"ortalama({', '.join(map(str, v))})")
    v5 = [float(r["kat"]) for r in MAL if r["yontem"] == y]
    ekle(id=f"MAL-{y}-5kosul-kat", tur="turetilmis", metrik="maliyet_kat_5kosul_ort", yontem=y,
         veri_seti="CIFAR-10 train45k", kume="val", kosul="5 koşul", seed_ozeti="5 koşul ort",
         deger=round(float(np.mean(v5)), 3), birim="×", aralik=[min(v5), max(v5)],
         kaynak_dosya="WS/sonuclar/maliyet.csv", kaynak_satir="sütun kat", turetim="ortalama")
# H04 toplam algoritmik süre çapraz doğrulama (val koşumları vs maliyet.csv)
for r in MAL:
    if r["yontem"] == "H04":
        v = np.mean(list(acc("val", "H04", r["kosul"], anahtar="toplam_algoritmik_egitim_sn").values()))
        capraz.append(f"maliyet.csv H04 {r['kosul']}: csv {r['toplam_alg_egitim_sn']} / koşum ort {v:.2f}")

AB = list(csv.DictReader(open(f"{S}/ablasyon.csv")))
for i, r in enumerate(AB):
    for f_ in ["dGO_val", "p_es_GO_val", "p_W_GO_val", "dSym0_val", "p_es_sym0_val", "p_W_sym0_val",
               "dGO_test", "p_es_GO_test", "p_W_GO_test", "dSym0_test", "p_es_sym0_test", "p_W_sym0_test"]:
        if r[f_] not in ("", "nan"):
            ekle(id=f"AB-{i+2}-{f_}", tur="csv", metrik=f_, yontem=r["varyant"], referans=r["ebeveyn"],
                 veri_seti=VERI["test" if "test" in f_ else "val"], kume="test" if "test" in f_ else "val",
                 kosul="GO" if "GO" in f_ else "sym0", seed_ozeti=f"n={r['n']}", deger=float(r[f_]),
                 birim="p" if f_.startswith("p_") else "puan", kaynak_dosya="WS/sonuclar/ablasyon.csv",
                 kaynak_satir=f"satır {i+2}, sütun {f_}", aciklama=r["degisiklik"], karar=r["karar"])
    if r["varyant"] == "OOS K=4":
        kos = r["kosullar"]
        nums = re.findall(r"P \.(\d+) / R \.(\d+) / kalan(?: gürültü)? \.(\d+)", r["tani"])
        for (pp, rr, kk), ad in zip(nums, ["insample", "oos"]):
            for f_, v_ in (("precision", pp), ("recall", rr), ("kalan_gurultu", kk)):
                ekle(id=f"AB-{i+2}-{ad}-{f_}", tur="csv", metrik=f"cleanlab_{ad}_{f_}", yontem=f"cleanlab {ad}",
                     veri_seti=VERI["train"], kume="val", kosul=kos, seed_ozeti="s0-4 ort", deger=float("0." + v_),
                     birim="kesir", kaynak_dosya="WS/sonuclar/ablasyon.csv", kaynak_satir=f"satır {i+2}, sütun tani",
                     aciklama=r["degisiklik"])

VT = list(csv.DictReader(open(f"{S}/val-test-tutarlilik.csv")))
for i, r in enumerate(VT):
    for f_ in ["test_eksi_val_puan", "aynimodel_test_eksi_val_ort", "aynimodel_test_eksi_val_std"]:
        ekle(id=f"VT-{r['yontem']}-{r['kosul']}-{f_}", tur="csv", metrik=f_, yontem=r["yontem"],
             veri_seti="val5k ↔ test10k", kume="test", kosul=r["kosul"], seed_ozeti="s0-4", deger=float(r[f_]),
             birim="puan", kaynak_dosya="WS/sonuclar/val-test-tutarlilik.csv", kaynak_satir=f"satır {i+2}, sütun {f_}")

# ------------------------------------------------------------------ 4. replikasyon + literatür
rv = {s: r["m"]["rep_acc"] for s, r in rep.items()}; rn = {s: r["m"]["rep_acc_notta"] for s, r in rep.items()}
ozet_kaydi("rep", "baseline", "rep50k", rv, "rep_acc", "anahtar rep_acc")
ozet_kaydi("rep", "baseline", "rep50k", rn, "rep_acc_notta", "anahtar rep_acc_notta")
LIT = "WS/notlar/literatur-cipa.md"
for id_, met, val, birim, sat, ack in [
    ("L-001", "rep_acc_lit", 94.01, "%", "satır 20", "airbench94_muon.py README tablo 1 + docstring; A100, TTA2"),
    ("L-002", "rep_acc_lit_n", 200, "koşum", "satır 20", "airbench94_muon docstring 'n=200 trials'"),
    ("L-003", "rep_std_lit_vekil", 0.128, "%", "satır 23", "legacy airbench94 1×/TTA açık, makale Tablo 4; muon std bildirilmemiş → vekil"),
    ("L-004", "rep_std_lit_vekil_n", 10000, "koşum", "satır 23", "makale Tablo 4"),
    ("L-005", "rep_acc_notta_lit", 93.25, "%", "satır 24", "legacy airbench94 TTA kapalı, makale Tablo 4 (n=10000)"),
    ("L-006", "rep_sure_lit", 2.59, "s", "satır 20", "A100 400 W; donanım farkı nedeniyle kıyaslanmaz"),
]:
    ekle(id=id_, tur="literatur", metrik=met, yontem="airbench94 (Jordan 2024)", veri_seti=VERI["rep"], kume="rep",
         kosul="temiz 50k", seed_ozeti="—", deger=val, birim=birim, kaynak="literatur",
         atif="jordan_2024_airbench" if id_ in ("L-003", "L-004", "L-005") else "jordan_2024_airbenchrepo",
         kaynak_dosya=LIT, kaynak_satir=sat, aciklama=ack)
ekle(id="L-007", tur="literatur", metrik="replikasyon_toleransi", yontem="kapı", veri_seti=VERI["rep"], kume="rep",
     kosul="temiz 50k", seed_ozeti="—", deger=0.26, birim="puan", kaynak="literatur", atif="jordan_2024_airbench",
     kaynak_dosya="WS/sonuclar/replikasyon.md", kaynak_satir="satır 7 (Tolerans ±0.0026)",
     aciklama="2 × 0.128 (literatur-cipa.md §2)")

# ------------------------------------------------------------------ 4b. E01 epoch taraması (val-only mekanizma ölçümü)
# Kart: WS/hipotezler/E01.md (ön-kayıt 06:54). 8 epoch noktası = ebeveyn baseline-<k> s0–4 koşumları (yeniden koşulmadı).
# İstatistik karttaki gibi: seed'ler süreçler arası nondeterminizm nedeniyle eşleştirilemez → birincil Welch t +
# bağımsız-hücre bootstrap (20 000, default_rng(0)); eşleştirilmiş t yalnız nominal (seed indeksiyle) ikincil olarak verilir.
E01_NOT = "test açıldıktan sonra yapılan val-only mekanizma ölçümü (E01; test kilidi 2026-10-09 05:08 açıldı, E01 06:58–08:08)"
E01_EP = [8, 16, 32]
E01_KOS = ["sym0", "sym40", "asym40"]
E01_GKOS = ["sym40", "asym40"]
E01_UYARI = ("E01 aşama-3 bant aşımı (WS/sonuclar/beklenti-e01-asama3.md; deney-gunlugu.md 08:10): büyüklük ön-kayıtlı bandı "
             "aştı = beklenti az tahmin; yön ön-kayıtla uyumlu, kod hatası belirtisi yok (sym0 monoton artıyor, ezber monoton, "
             "degisiklik_devrede=1, adim=22·E). Bantlar değiştirilmedi.")
# Ön-kayıtlı bantlar (WS/hipotezler/E01.md 'Beklenen etki' B1–B3; birim puan / ezber kesir×100)
E01_BANT = {("train_fit_noisy", "sym40", 16): (6, 25), ("train_fit_noisy", "sym40", 32): (8, 60),
            ("train_fit_noisy", "asym40", 16): (35, 60), ("train_fit_noisy", "asym40", 32): (38, 85),
            ("gap", "sym40", 16): (6.3, 9.5), ("gap", "sym40", 32): (6.5, 12.0),
            ("gap", "asym40", 16): (7.6, 11.5), ("gap", "asym40", 32): (7.8, 14.0),
            ("d_sym0", "sym0", 16): (-0.3, 1.0), ("d_sym0", "sym0", 32): (-0.3, 1.6),
            # B4: kehanet erken durdurma başlığı 32 ep ≥ 8 ep (≈0) ve ≤ 1 puan
            **{("erken_durdurma_kehanet_basligi", k_, 32): (0.0, 1.0) for k_ in ("sym0", "sym40", "asym40")}}
# aşama-3 kapı bandı (val_acc; WS/sonuclar/beklenti-e01-asama3.md, kuyruk_uret.py mekanik formülü)
E01_KAPI = {("sym0", 16): (0.9297, 0.9485), ("sym40", 16): (0.8359, 0.8843), ("asym40", 16): (0.8075, 0.8797),
            ("sym0", 32): (0.9294, 0.9548), ("sym40", 32): (0.8111, 0.8881), ("asym40", 32): (0.7825, 0.8837)}
E01_RE = re.compile(r"^\d{8}-\d{6}_e01-ep(16|32)-(sym0|sym40|asym40)_s(\d+)$")
e01 = {}
e01_duman = {}
for d in sorted(glob.glob(f"{WS}/runs/*e01-ep*_s*")):
    b = os.path.basename(d)
    if "c10n" in b:
        continue      # N01 CIFAR-10N pilotunun 32 epoch koşumları (2026-11-26) E01'e ait değil; §4e'de okunur
    if not os.path.exists(f"{d}/.done") or json.load(open(f"{d}/.done")).get("rc") != 0:
        continue
    m = json.load(open(f"{d}/metrics.json"))
    mm = E01_RE.match(b)
    if not mm:
        e01_duman[b] = dict(dir=d, m=m, run_id=b)
        continue
    E_, k, s = int(mm.group(1)), mm.group(2), int(mm.group(3))
    assert (E_, k, s) not in e01, b
    # kart eşik (4): literal değişimi devrede
    assert m["adim_sayisi"] == 22 * E_ and m["epoch_sayisi"] == E_ and m["degisiklik_devrede"] == 1, b
    assert m["ebeveyn_run_id"] == R("val", "baseline", k, s)["run_id"], b
    e01[(E_, k, s)] = dict(dir=d, m=m, run_id=b)
for k in E01_KOS:
    for s in SEED:
        e01[(8, k, s)] = R("val", "baseline", k, s)
assert len(e01) == 45, len(e01)


def e01_es(r):
    e = json.load(open(r["dir"] + "/egri.json"))
    tv = np.array([x["val_acc_notta"] for x in e])
    return float(tv.max() - tv[-1]), len(e)


E01_RUN_ANAH = ["val_acc", "val_noisy_acc", "train_fit_noisy", "train_fit_true_on_noisy", "train_acc_clean_subset",
                "egitim_sure_sn", "adim_sayisi", "epoch_sayisi", "ece_val_tta2", "val_kacak_ort5", "degisiklik_devrede",
                "val_acc_notta_en_iyi_epoch", "val_acc_notta_en_iyi_epoch_deger"]
for (E_, k, s), r in sorted(e01.items()):
    if E_ == 8:
        continue      # 8-epoch koşum kayıtları R-VAL-baseline-<k>-s<s>-* olarak zaten defterde
    for a in E01_RUN_ANAH:
        if a not in r["m"] or r["m"][a] is None:
            continue
        ekle(id=f"R-E01-ep{E_}-{k}-s{s}-{a}", tur="kosum", metrik=a, yontem=f"baseline {E_} epoch (E01)",
             veri_seti=VERI["train" if a.startswith("train_") else "val"], kume="val", kosul=k, seed=s,
             seed_ozeti=f"s{s}", epoch_butcesi=E_, deger=r["m"][a],
             birim="s" if a.endswith("_sn") else ("adet" if a in ("adim_sayisi", "epoch_sayisi", "degisiklik_devrede",
                                                                    "val_acc_notta_en_iyi_epoch") else "kesir"),
             kaynak_dosya=rel(r["dir"]) + "/metrics.json", kaynak_satir=f"anahtar {a}", run_id=r["run_id"],
             ebeveyn_run_id=r["m"]["ebeveyn_run_id"], hipotez="E01", **{"not": E01_NOT})
# E=8 birebirlik koşumu (kart eşik 6) + foreground 16-ep zamanlama dumanı: hücrelere GİRMEZ, kontrol kaydı
for b, r in sorted(e01_duman.items()):
    ekle(id=f"R-E01-kontrol-{b.split('_', 1)[1]}-val_acc", tur="kosum", metrik="val_acc",
         yontem=f"E01 geliştirici kontrolü ({b.split('_', 1)[1]})", veri_seti=VERI["val"], kume="val", kosul="sym40",
         seed=r["m"]["seed"], seed_ozeti=f"s{r['m']['seed']}", epoch_butcesi=r["m"]["epoch_sayisi"], deger=r["m"]["val_acc"],
         birim="kesir", kaynak_dosya=rel(r["dir"]) + "/metrics.json", kaynak_satir="anahtar val_acc", run_id=b,
         aciklama="Hücre istatistiklerine girmez. ep8: kanca E=8'de davranış değiştirmiyor mu (kart eşik 6: "
                  "0.8743 ± 3·0.0012·√2); ep16: foreground zamanlama dumanı.", hipotez="E01", **{"not": E01_NOT})

e01_csv = []   # WS/sonuclar/e01-ozet.csv satırları


def e01_dd(E_, k, a):
    return {s: e01[(E_, k, s)]["m"][a] for s in SEED}


def e01_bant(anahtar, k, E_, v):
    b = E01_BANT.get((anahtar, k, E_))
    if b is None:
        return None, None, ""
    return b[0], b[1], ("bant içi" if b[0] <= v <= b[1] else ("bant ÜSTÜ" if v > b[1] else "bant ALTI"))


def e01_ozet(E_, k, metrik, dd, birim="%", olcek=100, uyari=None, bant_anah=None):
    v = arr(dd) * olcek
    ids = ([f"R-VAL-baseline-{k}-s{s}-{metrik}" for s in SEED] if E_ == 8 and metrik != "erken_durdurma_kehanet_basligi"
           else [f"R-E01-ep{E_}-{k}-s{s}-{metrik}" for s in SEED])
    rid = f"A-E01-ep{E_}-{k}-{metrik}"
    alt, ust, durum = e01_bant(bant_anah or metrik, k, E_, float(v.mean()))
    ek = dict(bant_onkayit=[alt, ust], bant_durumu=durum) if alt is not None else {}
    ekle(id=rid, tur="ozet", metrik=metrik, yontem=f"baseline {E_} epoch (E01)", veri_seti=VERI["train" if metrik.startswith("train_") else "val"],
         kume="val", kosul=k, epoch_butcesi=E_, seed_ozeti="s0-4 (n=5)", n=5, deger=round(float(v.mean()), 4),
         ort=round(float(v.mean()), 4), std=round(float(v.std(ddof=1)), 4), birim=birim,
         seed_degerleri=[round(float(x), 4) for x in v], **_tam_alanlar(v),
         kaynak_dosya=("WS/runs/*_baseline-%s_s{0..4}/" % k if E_ == 8 else "WS/runs/*_e01-ep%d-%s_s{0..4}/" % (E_, k)) +
                      ("egri.json" if metrik == "erken_durdurma_kehanet_basligi" else "metrics.json"),
         kaynak_satir=("egri.json val_acc_notta: max − son" if metrik == "erken_durdurma_kehanet_basligi" else f"anahtar {metrik}"),
         turetim=f"ortalama ± std(ddof=1), 5 seed; kayıtlar {ids[0]} … {ids[-1]}" +
                 ("; 8 epoch = ebeveyn baseline koşumları" if E_ == 8 else ""),
         hipotez="E01", **ek, **({"uyari": uyari} if uyari else {}), **{"not": E01_NOT})
    e01_csv.append(dict(tur="ozet", epoch=E_, kosul=k, metrik=metrik, n=5, ort=round(float(v.mean()), 4),
                        std=round(float(v.std(ddof=1)), 4), se="", ga_alt="", ga_ust="", p_es="", p_W="",
                        seed_degerleri=" ".join(f"{x:.4f}" for x in v), bant_alt=alt if alt is not None else "",
                        bant_ust=ust if ust is not None else "", bant_durumu=durum, kanit_id=rid))
    return rid


def welch_ss(cells):
    """cells: [(işaret, değerler)] → (tahmin, SE, df, p). Welch-Satterthwaite (kart İstatistik ii)."""
    est = sum(sg_ * np.mean(x) for sg_, x in cells)
    vn = [np.var(x, ddof=1) / len(x) for _, x in cells]
    se = float(np.sqrt(sum(vn)))
    df = float(sum(vn) ** 2 / sum(q ** 2 / (len(x) - 1) for q, (_, x) in zip(vn, cells)))
    p = float(2 * stats.t.sf(abs(est / se), df))
    return float(est), se, df, p


def boot_cells(cells, B=20000):
    r = np.random.default_rng(0)
    tot = np.zeros(B)
    for sg_, x in cells:
        x = np.asarray(x)
        tot += sg_ * x[r.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))]


for E_ in E01_EP:
    for k in E01_KOS:
        kapi = E01_KAPI.get((k, E_))
        mu = float(np.mean(list(e01_dd(E_, k, "val_acc").values())))
        uy = E01_UYARI if (kapi and not (kapi[0] <= mu <= kapi[1])) else None
        e01_ozet(E_, k, "val_acc", e01_dd(E_, k, "val_acc"), uyari=uy)
        if k != "sym0":
            for a in ["train_fit_noisy", "train_fit_true_on_noisy", "val_noisy_acc"]:
                dd = e01_dd(E_, k, a)
                alt, ust, durum = e01_bant(a, k, E_, float(np.mean(list(dd.values()))) * 100)
                e01_ozet(E_, k, a, dd, uyari=E01_UYARI if durum.startswith("bant Ü") or durum.startswith("bant A") else None)
        e01_ozet(E_, k, "train_acc_clean_subset", e01_dd(E_, k, "train_acc_clean_subset"))
        e01_ozet(E_, k, "egitim_sure_sn", e01_dd(E_, k, "egitim_sure_sn"), birim="s", olcek=1)
        es = {}
        for s in SEED:
            es[s], ne = e01_es(e01[(E_, k, s)])
            assert ne == E_, (E_, k, s, ne)
        _a, _u, _d = e01_bant("erken_durdurma_kehanet_basligi", k, E_, float(np.mean(list(es.values()))) * 100)
        e01_ozet(E_, k, "erken_durdurma_kehanet_basligi", es, birim="puan",
                 uyari=E01_UYARI + " B4 (≤1 puan) aşıldı: LR sönümüne rağmen temiz-val eğrisi tepe yapıp düşüyor (ezber fazı)."
                 if _d.startswith("bant Ü") else None)

# gürültü boşluğu Gap_E,k = ort val_acc(sym0,E) − ort val_acc(k,E)  [puan]
for E_ in E01_EP:
    for k in E01_GKOS:
        x0, xk = arr(e01_dd(E_, "sym0", "val_acc")) * 100, arr(e01_dd(E_, k, "val_acc")) * 100
        est, se, df, p = welch_ss([(1, x0), (-1, xk)])
        bt = boot_cells([(1, x0), (-1, xk)])
        alt, ust, durum = e01_bant("gap", k, E_, est)
        rid = f"A-E01-ep{E_}-{k}-gurultu_boslugu"
        ekle(id=rid, tur="turetilmis", metrik="gurultu_boslugu", yontem=f"baseline {E_} epoch (E01)", veri_seti=VERI["val"],
             kume="val", kosul=f"sym0−{k}", epoch_butcesi=E_, seed_ozeti="s0-4 her hücre (n=5+5, eşleştirilmemiş)", n=5,
             deger=round(est, 3), deger_tam=float(est), ort=round(est, 3), se_welch=round(se, 3), se_welch_tam=float(se),
             std=round(float(np.std(x0 - xk, ddof=1)), 3), std_notu="seed-indeksi eşli farkların std'si (nominal)",
             boot95=[round(bt[0], 3), round(bt[1], 3)], birim="puan",
             bant_onkayit=[alt, ust] if alt is not None else None, bant_durumu=durum,
             kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
             turetim=f"Gap = ort(A-E01-ep{E_}-sym0-val_acc) − ort(A-E01-ep{E_}-{k}-val_acc); SE Welch; bootstrap 20k "
                     "bağımsız hücre (default_rng(0))", hipotez="E01",
             **({"uyari": E01_UYARI} if durum.startswith("bant Ü") else {}), **{"not": E01_NOT})
        e01_csv.append(dict(tur="bosluk", epoch=E_, kosul=k, metrik="gurultu_boslugu(sym0-k)", n=5, ort=round(est, 4),
                            std=round(float(np.std(x0 - xk, ddof=1)), 4), se=round(se, 4), ga_alt=round(bt[0], 4),
                            ga_ust=round(bt[1], 4), p_es="", p_W="", seed_degerleri=" ".join(f"{x:.4f}" for x in x0 - xk),
                            bant_alt=alt, bant_ust=ust, bant_durumu=durum, kanit_id=rid))

# epoch kıyasları: 8↔16, 8↔32, 16↔32
E01_C = {}
for a_, b_ in ((8, 16), (8, 32), (16, 32)):
    for k in E01_KOS:
        mets = ["val_acc", "train_acc_clean_subset", "egitim_sure_sn", "erken_durdurma_kehanet_basligi"] + \
               (["train_fit_noisy", "train_fit_true_on_noisy"] if k != "sym0" else [])
        for met in mets:
            if met == "erken_durdurma_kehanet_basligi":
                A = arr({s: e01_es(e01[(a_, k, s)])[0] for s in SEED}) * 100; B = arr({s: e01_es(e01[(b_, k, s)])[0] for s in SEED}) * 100
                olc, br = 100, "puan"
            elif met == "egitim_sure_sn":
                A, B = arr(e01_dd(a_, k, met)), arr(e01_dd(b_, k, met)); olc, br = 1, "s"
            else:
                A, B = arr(e01_dd(a_, k, met)) * 100, arr(e01_dd(b_, k, met)) * 100; olc, br = 100, "puan"
            est, se, df, pw = welch_ss([(1, B), (-1, A)])
            pe = float(stats.ttest_rel(B, A).pvalue)
            bt = boot_cells([(1, B), (-1, A)])
            alt = ust = None; durum = ""
            if met == "val_acc" and k == "sym0" and a_ == 8:
                alt, ust, durum = e01_bant("d_sym0", "sym0", b_, est)
            rid = f"C-E01-{met}-ep{b_}vep{a_}-{k}"
            E01_C[rid] = dict(est=est, pw=pw, pe=pe, bt=bt)
            ekle(id=rid, tur="kiyas", metrik=f"delta_{met}", yontem=f"baseline {b_} epoch (E01)",
                 referans=f"baseline {a_} epoch", veri_seti=VERI["train" if met.startswith("train_") else "val"],
                 kume="val", kosul=k, n=5, seed_ozeti="s0-4 (n=5+5; birincil Welch, eşleştirilmiş nominal)",
                 deger=round(est, 3), deger_tam=float(est), birim=br, se_welch=round(se, 3), se_welch_tam=float(se), df_welch=round(df, 2), p_W=pw, p_es=pe,
                 boot95=[round(bt[0], 3), round(bt[1], 3)],
                 anlamli=bool(pw < .05), anlamlilik_tanimi="E01 kartı: Welch t iki yönlü < .05 (birincil); p_es seed "
                 "indeksiyle nominal eşleştirme (süreçler arası nondeterminizm; teshis-determinizm.md) — yalnız ikincil",
                 bant_onkayit=[alt, ust] if alt is not None else None, bant_durumu=durum,
                 kaynak_dosya="WS/runs/*/metrics.json" + (" + egri.json" if met.startswith("erken") else ""),
                 kaynak_satir=f"anahtar {met}", turetim=f"Δ = ort(A-E01-ep{b_}-{k}-{met}) − ort(A-E01-ep{a_}-{k}-{met})",
                 hipotez="E01", **{"not": E01_NOT})
            e01_csv.append(dict(tur="kiyas", epoch=f"{b_}v{a_}", kosul=k, metrik=f"delta_{met}", n=5, ort=round(est, 4),
                                std="", se=round(se, 4), ga_alt=round(bt[0], 4), ga_ust=round(bt[1], 4),
                                p_es=f"{pe:.3g}", p_W=f"{pw:.3g}", seed_degerleri="", bant_alt=alt if alt is not None else "",
                                bant_ust=ust if ust is not None else "", bant_durumu=durum, kanit_id=rid))
# ΔGap_E = Gap_E − Gap_ref (dört bağımsız hücre)
for a_, b_ in ((8, 16), (8, 32), (16, 32)):
    for k in E01_GKOS:
        cells = [(1, arr(e01_dd(b_, "sym0", "val_acc")) * 100), (-1, arr(e01_dd(b_, k, "val_acc")) * 100),
                 (-1, arr(e01_dd(a_, "sym0", "val_acc")) * 100), (1, arr(e01_dd(a_, k, "val_acc")) * 100)]
        est, se, df, p = welch_ss(cells)
        bt = boot_cells(cells)
        rid = f"C-E01-dGap-ep{b_}vep{a_}-{k}"
        E01_C[rid] = dict(est=est, pw=p, bt=bt)
        ekle(id=rid, tur="kiyas", metrik="delta_gurultu_boslugu", yontem=f"baseline {b_} epoch (E01)",
             referans=f"baseline {a_} epoch", veri_seti=VERI["val"], kume="val", kosul=f"sym0−{k}", n=5,
             seed_ozeti="4 hücre × 5 seed, bağımsız", deger=round(est, 3), deger_tam=float(est), birim="puan", se_welch=round(se, 3), se_welch_tam=float(se),
             df_welch=round(df, 2), p_W=p, boot95=[round(bt[0], 3), round(bt[1], 3)], anlamli=bool(bt[0] > 0 or bt[1] < 0),
             anlamlilik_tanimi="E01 kartı: bootstrap %95 GA 0'ı dışlar (kova ölçütü); Welch-Satterthwaite p ek bilgi",
             kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
             turetim=f"ΔGap = (sym0−{k})_{b_}ep − (sym0−{k})_{a_}ep; bootstrap 20k dört bağımsız hücre (default_rng(0))",
             hipotez="E01", **{"not": E01_NOT})
        e01_csv.append(dict(tur="kiyas", epoch=f"{b_}v{a_}", kosul=k, metrik="delta_gurultu_boslugu", n=5, ort=round(est, 4),
                            std="", se=round(se, 4), ga_alt=round(bt[0], 4), ga_ust=round(bt[1], 4), p_es="",
                            p_W=f"{p:.3g}", seed_degerleri="", bant_alt="", bant_ust="", bant_durumu="", kanit_id=rid))
# Ön-kayıtlı kova (32 epoch; kart 'Ön-kayıtlı yorum kovaları')
for k in E01_GKOS:
    ez = E01_C[f"C-E01-train_fit_noisy-ep32vep8-{k}"]; dg = E01_C[f"C-E01-dGap-ep32vep8-{k}"]
    ez32 = float(np.mean(list(e01_dd(32, k, "train_fit_noisy").values())))
    if ez["est"] >= 1 and ez["pw"] < .05 and dg["bt"][0] > 0:
        kova = "K-DESTEK"
    elif dg["bt"][1] < 0:
        kova = "K-YANLIŞ"
    elif ez32 < 0.10 and (dg["est"] < 0.5 or dg["bt"][0] <= 0):
        kova = "K-ZAYIF"
    else:
        kova = "K-KISMİ"
    ekle(id=f"K-E01-{k}-kova", tur="karar", metrik="e01_kova_32ep", yontem="E01", veri_seti=VERI["val"], kume="val",
         kosul=k, seed_ozeti="s0-4", deger=kova, birim="kategori", kaynak_dosya="WS/hipotezler/E01.md",
         kaynak_satir="'Ön-kayıtlı yorum kovaları' satırı",
         turetim=f"Δezber_32 = {ez['est']:.2f} puan (Welch p={ez['pw']:.2g}); ΔGap_32 = {dg['est']:.2f} puan, "
                 f"boot %95 GA [{dg['bt'][0]:.2f}, {dg['bt'][1]:.2f}]; kaynak C-E01-train_fit_noisy-ep32vep8-{k}, "
                 f"C-E01-dGap-ep32vep8-{k}" + ("" if k == "sym40" else "; asym40'ta MDE≈1.6 → kova yön olarak raporlanır"),
         hipotez="E01", uyari=E01_UYARI, **{"not": E01_NOT})
    e01_csv.append(dict(tur="kova", epoch=32, kosul=k, metrik="e01_kova", n=5, ort=kova, std="", se="", ga_alt="",
                        ga_ust="", p_es="", p_W="", seed_degerleri="", bant_alt="", bant_ust="", bant_durumu="",
                        kanit_id=f"K-E01-{k}-kova"))
# Deney çalışma alanı salt-okunur: e01-ozet.csv yalnız karşılaştırılır; içerik farklıysa makale tarafına yazılır.
import io  # noqa: E402
_buf = io.StringIO(newline="")
_buf.write(f"# uretici: {M}/evidence/scripts/build_evidence.py (E01 bölümü); {E01_NOT}; birim: ozet val/train = %, "
           "egitim_sure_sn = s, kiyas/bosluk = puan (sure kıyası s); 8 epoch = ebeveyn baseline koşumları\n")
_w = csv.DictWriter(_buf, fieldnames=list(e01_csv[0].keys()))
_w.writeheader(); _w.writerows(e01_csv)
E01_CSV = f"{S}/e01-ozet.csv"
if os.path.exists(E01_CSV) and open(E01_CSV, newline="").read() == _buf.getvalue():
    capraz.append(f"E01: {sum(1 for k in e01 if k[0] != 8)} koşum (+15 ebeveyn) → {E01_CSV} ({len(e01_csv)} satır) birebir aynı")
else:
    E01_CSV = f"{M}/evidence/e01-ozet.csv"
    open(E01_CSV, "w", newline="").write(_buf.getvalue())
    capraz.append(f"UYARI E01: WS/sonuclar/e01-ozet.csv yeniden üretimle aynı değil → {E01_CSV}")
    print("UYARI: WS/sonuclar/e01-ozet.csv farklı; yeni içerik", E01_CSV)

# ------------------------------------------------------------------ 4c. nitel panel (F6) popülasyon sayıları
# Kaynak:'nin scripts/nitel_panel.py çıktısı (M/figures/data/nitel/; test seti kullanılmadı).
NIT = f"{M}/figures/data/nitel/nitel_sayim.csv"
NITK = json.load(open(f"{M}/figures/data/nitel/nitel_kaynak.json"))
assert NITK["test_seti_kullanildi"] is False
for i, r in enumerate(csv.DictReader(open(NIT))):
    run = NITK["kosul_detay"][r["kosul"]]
    for f_, b_ in (("populasyon_n", "adet"), ("populasyon_oran_45k", "kesir"), ("secilen_n", "adet")):
        ekle(id=f"NIT-{r['kosul']}-s{r['seed']}-{r['kategori']}-{f_}", tur="csv", metrik=f"nitel_{f_}",
             yontem=r["kategori"], veri_seti=VERI["train"], kume="train", kosul=r["kosul"], seed=int(r["seed"]),
             seed_ozeti=f"s{r['seed']}", deger=float(r[f_]) if b_ == "kesir" else int(r[f_]), birim=b_,
             kaynak_dosya="M/figures/data/nitel/nitel_sayim.csv", kaynak_satir=f"satır {i+2}, sütun {f_}",
             aciklama=f"H02 run {run['h02_run']}, H04 run {run['h04_run']}, öğretmen {run['baseline_ogretmen_run']}; "
                      f"seçim ölçütü nitel_kaynak.json:secim_olcutu")

# ------------------------------------------------------------------ 4d. Faz 5 tur 1 kanıt deltası (review.md)
# OGR-* (4.1), ORT-* (1.2), GVAL-*/C-VALN-*/A-VAL-*-val_noisy_acc (5.3/9.x), ESIT-* (4.2), H01K-*/CH-* (0.1/7.1).
# Yalnız CPU, mevcut koşum çıktıları; ayrıntı evidence/scripts/tur1_delta.py. torch gerekir (WS venv).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tur1_delta  # noqa: E402
tur1_delta.uret(globals())

# ------------------------------------------------------------------ 4e. Faz 8: tablo yeniden üretimi için ham koşum kayıtları
# (i) maliyet katları doğrudan koşum sürelerinden (sonuclar/maliyet.csv'nin 2 ondalıklı ara yuvarlaması kullanılmaz);
# (ii) dedektör tanısı: aynı cleanlab filtresi örneklem-içi TTA2 olasılıklarıyla (analiz/stats_audit.py ile aynı tanım);
# (iii) H01 gürültü boşluğu değişimi sym0−GO işaret kuralıyla (Tablo E01 ile aynı); (iv) N01 CIFAR-10N pilotu;
# (v) deney turlarının koşum sayıları runs/BILDIRIM.log'dan. Hepsi salt-okur, CPU.
def _sure(run_id):
    return json.load(open(f"{WS}/runs/{run_id}/metrics.json"))["egitim_sure_sn"]


def _mal_ekle(y, k, pay, tanim):
    tb_ = arr(acc("val", "baseline", k, anahtar="egitim_sure_sn"))
    v = float(np.mean(pay) / tb_.mean())
    ekle(id=f"MAL-HAM-{y}-{k}-kat", tur="turetilmis", metrik="maliyet_kat", yontem=y, veri_seti=VERI["train"], kume="val",
         kosul=k, seed_ozeti="s0-4 ort", deger=round(v, 4), deger_tam=v, birim="×", kaynak_dosya="WS/runs/*/metrics.json",
         kaynak_satir="anahtar egitim_sure_sn / toplam_algoritmik_egitim_sn",
         turetim=f"ort_s({tanim}) / ort_s(temel egitim_sure_sn); sonuclar/maliyet.csv ara yuvarlaması kullanılmadı")
    return v


MAL_HAM = {}
for k in KOS:
    MAL_HAM[("H02", k)] = _mal_ekle("H02", k, [R("val", "H02", k, s)["m"]["egitim_sure_sn"] +
                                               _sure(R("val", "H02", k, s)["m"]["ebeveyn_run_id"]) for s in SEED],
                                    "öğrenci egitim_sure_sn + ebeveyn öğretmen egitim_sure_sn")
    MAL_HAM[("H04", k)] = _mal_ekle("H04", k, [R("val", "H04", k, s)["m"]["toplam_algoritmik_egitim_sn"] for s in SEED],
                                    "toplam_algoritmik_egitim_sn")
    MAL_HAM[("H01", k)] = _mal_ekle("H01", k, [R("val", "H01", k, s)["m"]["egitim_sure_sn"] for s in SEED], "egitim_sure_sn")
for k in ("sym0", "sym40"):
    MAL_HAM[("H05", k)] = _mal_ekle("H05", k, [R("val", "H05", k, s)["m"]["egitim_sure_sn"] +
                                               _sure(R("val", "H05", k, s)["m"]["ogretmen_run_id"]) for s in SEED],
                                    "öğrenci egitim_sure_sn + öğretmen (ogretmen_run_id) egitim_sure_sn")
MAL_HAM[("H03", "asym40")] = _mal_ekle("H03", "asym40", [R("val", "H03", "asym40", s)["m"]["egitim_sure_sn"] for s in SEED],
                                       "egitim_sure_sn")
for y in ("H02", "H04"):
    v = float(np.mean([MAL_HAM[(y, k)] for k in GOK]))
    ekle(id=f"MAL-HAM-{y}-GO-kat", tur="turetilmis", metrik="maliyet_kat_GO_ort", yontem=y, veri_seti=VERI["train"],
         kume="val", kosul="GO", seed_ozeti="4 koşul ort", deger=round(v, 4), deger_tam=v, birim="×",
         aralik=[min(MAL_HAM[(y, k)] for k in GOK), max(MAL_HAM[(y, k)] for k in GOK)],
         kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir=", ".join(f"MAL-HAM-{y}-{k}-kat" for k in GOK),
         turetim="4 gürültülü koşulun katlarının ortalaması")

# (ii) dedektör tanısı (örneklem-içi TTA2)
from cleanlab.filter import find_label_issues  # noqa: E402
for k in ("sym40", "asym40"):
    P_, R_, KAL = [], [], []
    for s in SEED:
        z = np.load(f"{WS}/data/noisy/{k}_s{s}.npz")
        yn, msk = z["train_noisy"], z["train_mask"].astype(bool)
        pin = np.load(R("val", "baseline", k, s)["dir"] + "/preds.npz")["train_tta2"].astype(np.float64)
        pin = pin / pin.sum(1, keepdims=True)
        bay = find_label_issues(labels=yn, pred_probs=pin)
        P_.append((bay & msk).sum() / bay.sum()); R_.append((bay & msk).sum() / msk.sum()); KAL.append(msk[~bay].mean())
    for f_, vv, br in (("precision", P_, "kesir"), ("recall", R_, "kesir"), ("kalan_gurultu", np.array(KAL) * 100, "%")):
        vv = np.asarray(vv, float)
        ekle(id=f"TANI-{k}-insample_tta2-{f_}", tur="ozet", metrik=f"cleanlab_insample_tta2_{f_}", yontem="cleanlab örneklem-içi",
             veri_seti=VERI["train"], kume="val", kosul=k, n=5, seed_ozeti="s0-4", deger=round(float(vv.mean()), 4),
             ort=round(float(vv.mean()), 4), **_tam_alanlar(vv), birim=br,
             kaynak_dosya="WS/runs/*_baseline-<k>_s*/preds.npz + WS/data/noisy/<k>_s*.npz",
             kaynak_satir="anahtar train_tta2 (normalize) → cleanlab.filter.find_label_issues (varsayılan); train_mask",
             turetim="H04 ile aynı filtre, OOS yerine baseline öğretmeninin örneklem-içi TTA2 olasılıkları; eğitimsiz tanı")

# (iii) H01 Δboşluk, boşluk = sym0 − GO (Tablo E01 kuralı); p değerleri işaretten bağımsız
_gL, _gB = go("val", "H01"), go("val", "baseline")
_s0L, _s0B = acc("val", "H01", "sym0"), acc("val", "baseline", "sym0")
_bL = arr({s: (_s0L[s] - _gL[s]) * 100 for s in SEED}); _bB = arr({s: (_s0B[s] - _gB[s]) * 100 for s in SEED})
dbo = _bL - _bB
ekle(id="C-VAL-H01vbaseline-dBosluk", tur="kiyas", metrik="delta_bosluk_sym0_eksi_GO", yontem="H01", referans="baseline",
     veri_seti=VERI["val"], kume="val", kosul="sym0−GO", n=5, seed_ozeti="s0-4", deger=round(float(dbo.mean()), 3),
     deger_tam=float(dbo.mean()), birim="puan",
     p_es=float(stats.ttest_rel(_bL, _bB).pvalue), p_W=float(stats.ttest_ind(_bL, _bB, equal_var=False).pvalue),
     kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc",
     turetim="Δboşluk = ort_s[(sym0_H01−GO_H01)−(sym0_base−GO_base)] = −C-VAL-H01vbaseline-dGap")

# (iv) N01 CIFAR-10N pilotu (ön-kayıt analiz/faz7/N01_onkayit.md; test sonrası, yalnız val5k)
N01_RE = re.compile(r"^\d{8}-\d{6}_(baseline|h02-relabel|h04-cleanlab|e01-ep32)-(c10n-worst|c10n-aggre)_s(\d+)$")
n01 = {}
for d in sorted(glob.glob(f"{WS}/runs/*c10n*_s*")):
    b = os.path.basename(d); mm = N01_RE.match(b)
    if not mm or not os.path.exists(f"{d}/.done") or json.load(open(f"{d}/.done")).get("rc") != 0:
        continue
    key = (mm.group(1), mm.group(2), int(mm.group(3)))
    assert key not in n01, b
    n01[key] = dict(dir=d, m=json.load(open(f"{d}/metrics.json")), run_id=b)


def _n01v(y, kos, an, olc=100):
    return np.array([n01[(y, kos, s)]["m"][an] for s in SEED], float) * olc


def _ga(x):
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)]


N01_NOT = "N01 CIFAR-10N pilotu (ön-kayıtlı; test sonrası tasarlandı; yalnız val5k)"
for kos in ("c10n-worst", "c10n-aggre"):
    hat = {s: n01[("baseline", kos, s)]["m"]["n_gurultulu_train"] / n01[("baseline", kos, s)]["m"]["n_train"] for s in SEED}
    ozet_kaydi("val", "baseline", kos, hat, "egitim_gercek_gurultu_orani", "n_gurultulu_train / n_train",
               ek={"not": N01_NOT})
    for y, an in (("baseline", "train_fit_noisy"), ("baseline", "val_acc"), ("h02-relabel", "val_acc")) + \
            ((("h04-cleanlab", "val_acc"), ("h04-cleanlab", "toplam_algoritmik_egitim_sn"), ("baseline", "egitim_sure_sn"),
              ("e01-ep32", "train_fit_noisy"), ("e01-ep32", "val_acc")) if kos == "c10n-worst" else ()):
        x = _n01v(y, kos, an, 1 if an.endswith("_sn") else 100)
        ekle(id=f"A-N01-{y}-{kos}-{an}", tur="ozet", metrik=an, yontem=y, veri_seti=VERI["val" if an.startswith("val") else "train"],
             kume="val", kosul=kos, n=5, seed_ozeti="s0-4 (n=5)", deger=round(float(x.mean()), 4), ort=round(float(x.mean()), 4),
             std=round(float(x.std(ddof=1)), 4), **_tam_alanlar(x), ga95_tam=_ga(x), birim="s" if an.endswith("_sn") else "%",
             kaynak_dosya="WS/runs/*_%s-%s_s{0..4}/metrics.json" % (y, kos), kaynak_satir=f"anahtar {an}",
             run_id=[n01[(y, kos, s)]["run_id"] for s in SEED], **{"not": N01_NOT})
    tb_ = _n01v("baseline", kos, "val_acc")
    for y in ("h02-relabel",) + (("h04-cleanlab",) if kos == "c10n-worst" else ()):
        th = _n01v(y, kos, "val_acc"); d_ = th - tb_
        ekle(id=f"C-N01-{y}vbaseline-{kos}", tur="kiyas", metrik="delta_acc", yontem=y, referans="baseline", veri_seti=VERI["val"],
             kume="val", kosul=kos, n=5, seed_ozeti="s0-4 (n=5, eşleştirilmiş)", deger=round(float(d_.mean()), 3),
             deger_tam=float(d_.mean()), ga95_tam=_ga(d_), birim="puan", p_es=float(stats.ttest_rel(th, tb_).pvalue),
             p_W=float(stats.ttest_ind(th, tb_, equal_var=False).pvalue), ust_seed=int((d_ > 0).sum()),
             anlamli=bool(stats.ttest_rel(th, tb_).pvalue < .05 and stats.ttest_ind(th, tb_, equal_var=False).pvalue < .05),
             kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="anahtar val_acc", turetim="Δ = yöntem − temel; eşleştirilmiş + Welch t",
             **{"not": N01_NOT})
kap = float(_n01v("h04-cleanlab", "c10n-worst", "toplam_algoritmik_egitim_sn", 1).mean() /
            _n01v("baseline", "c10n-worst", "egitim_sure_sn", 1).mean())
ekle(id="MAL-N01-h04-cleanlab-c10n-worst-kat", tur="turetilmis", metrik="maliyet_kat", yontem="h04-cleanlab", veri_seti=VERI["train"],
     kume="val", kosul="c10n-worst", seed_ozeti="s0-4 ort", deger=round(kap, 4), deger_tam=kap, birim="×",
     kaynak_dosya="WS/runs/*/metrics.json", kaynak_satir="toplam_algoritmik_egitim_sn / temel egitim_sure_sn", **{"not": N01_NOT})

# (v) deney turları: runs/BILDIRIM.log'da rc=0 ile biten kayıtlı koşumlar (N01 hariç)
TUR_SINIR = {}
_bitti = []
for satir in open(f"{WS}/runs/BILDIRIM.log", encoding="utf-8"):
    p_ = satir.split()
    if len(p_) >= 3 and p_[1] == "KUYRUK-BAŞLADI":
        TUR_SINIR.setdefault(p_[2].split("-")[0], p_[0])
    if len(p_) >= 4 and p_[1] == "BİTTİ" and p_[3] == "rc=0":
        _bitti.append((p_[0], p_[2]))
TUR_SAY = {}
for ts, b in _bitti:
    ad = re.sub(r"^\d{8}-\d{6}_", "", b)
    if "c10n" in ad:
        continue
    sd = re.search(r"_s(\d+)(-\d+)?$", ad)
    var = ad[:sd.start()]
    if "e01" in var:
        tur = "E01"
    elif var.endswith("-test"):
        tur = "Test"
    elif ts < TUR_SINIR["tur1"]:
        tur = "0"
    elif ts < TUR_SINIR["tur2"]:
        tur = "1"
    else:
        tur = "2"
    if var.startswith(("duman", "onucus")):
        kat = "duman"
    elif var.startswith("grup"):
        kat = "grup"
    elif tur in ("Test", "E01", "0"):
        kat = "tam"
    elif var == "baseline-sym0" or (var == "h02-relabel-sym0" and int(sd.group(1)) >= 5):
        kat = "D01"
    else:
        kat = {"h01": "H01", "h02": "H02", "h03": "H03", "h04": "H04", "h05": "H05"}[var[:3]]
    TUR_SAY[(tur, kat)] = TUR_SAY.get((tur, kat), 0) + 1
for (tur, kat), n in sorted(TUR_SAY.items()):
    ekle(id=f"TUR-{tur}-{kat}-n", tur="sayim", metrik="kayitli_kosum_sayisi", yontem=kat, veri_seti="—", kume="—",
         kosul=f"tur {tur}", seed_ozeti="—", deger=n, birim="adet", kaynak_dosya="WS/runs/BILDIRIM.log",
         kaynak_satir="'BİTTİ <koşum> rc=0' satırları; tur = KUYRUK-BAŞLADI tur1/tur2 zamanına göre, -test → Test, e01 → E01; "
                      "c10n (N01) hariç")
ekle(id="TUR-toplam-n", tur="sayim", metrik="kayitli_kosum_sayisi", yontem="tümü", veri_seti="—", kume="—", kosul="tüm turlar",
     seed_ozeti="—", deger=sum(TUR_SAY.values()), birim="adet", kaynak_dosya="WS/runs/BILDIRIM.log",
     kaynak_satir="TUR-* toplamı")

# ------------------------------------------------------------------ 5. yaz
meta = {
    "donanim": "NVIDIA GeForce RTX 3050 Laptop GPU 4 GB (sürücü 580.178.04, cuDNN 9.1.0); torch 2.5.1+cu124, cleanlab 2.9.0",
    "tarih": "koşumlar 2026-10-08 23:32 – 2026-10-09 08:08 (E01 06:58–08:08); test kilidi tek açılış 2026-10-09 05:08",
    "tekrar_sayisi": 5,
    "kosul": "airbench94_muon @4c1b6d1 değiştirilmeden (compile varsayılan mod); train45k / val5k (temiz + gürültülü) / "
             "test10k kilitli; 8 epoch, 176 adım, TTA2; gürültü sym{0,10,20,40} (gerçek sınıf hariç) + asym{20,40} (Patrini)",
    "std_tanimi": "örneklem std (ddof=1); GA = t-dağılımı %95 (eşleştirilmiş fark)",
    "anlamlilik": "eşleştirilmiş t VE Welch t ikisi de < .05; koşul satırlarında Holm-5 düzeltilmiş p; GO birincil uç nokta (düzeltmesiz)",
    "birimler": "kesir = koşum düzeyi ham değer; % = özetlerde 100×; puan = yüzde puanı farkı",
    "uretici": "evidence/scripts/build_evidence.py",
    "ws": WS,
    "kapsam_disi_bu_tur": [],
    "nitel": "F6 karoları figures/tiles/nitel/scripts/nitel_panel.py); popülasyon sayıları NIT-* kayıtları",
    "e01": E01_NOT + "; 30 koşum 2026-10-09 06:58–08:08",
    "atlanan_kosum_rc_veya_metrics_eksik": atlanan,
    "uretim_zamani": datetime.now().isoformat(timespec="seconds"),
}
# ---- beklenti ihlali uyarıları (references/beklenti-ihlali.md)
UYARI = {
    "C-VAL-H01vbaseline-GO": "G2: LS ablasyonu GO'yu değiştirmiyor (+0.02, n.s.). Mekanizma devrede ölçüldü: metrics ls_egitim=0.0, "
        "kayip_vekili_cagri=352 (=2×176 adım), degisiklik_devrede=1 ve val ECE sym0 0.210→0.025 (A-VAL-baseline-sym0-ece_val_tta2, "
        "A-VAL-H01-sym0-ece_val_tta2). Bulgu olarak raporlanabilir; bağlı-olmayan mekanizma değil.",
    "C-VAL-H01vbaseline-dGap": "G2: bkz. C-VAL-H01vbaseline-GO (mekanizma ECE ile doğrulandı).",
    "C-VAL-H03vbaseline-asym40": "G1: gürültü geçiş bilgisi eklemek doğruluğu düşürüyor (−1.30). Teşhis WS/sonuclar/teshis-H03.md: "
        "cat↔dog takasında kayıp düzleşiyor (gerçek T ile de), dog seed değerleri 17/95/95/0/0 → seed-bağımlı sınıf çöküşü; "
        "clamp_orani=0, degisiklik_devrede=1. Mekanizma devrede; başarısız deneme olarak raporlanır.",
    "C-VAL-H05vH02-sym40": "G4 benzeri: yumuşak hedef (sert argmax'ın genellemesi) sym40'ta serten kötü (−0.76). hedef_argmax_degisen_oran "
        "H02 ile özdeş (0.404) → öğretmen aynı; fark hedef biçiminde. Kapatıldı (futility); GO ölçülmedi.",
}
for k_ in kayitlar:
    if k_["id"] in UYARI:
        k_["uyari"] = UYARI[k_["id"]]
eski_terk = {}
if os.path.exists(OUT):
    for k_ in json.load(open(OUT)).get("kayitlar", []):
        if k_.get("durum") == "terk":
            eski_terk[k_["id"]] = (k_["durum"], k_.get("paradigma"))
for k_ in kayitlar:
    if k_["id"] in eski_terk:
        k_["durum"], k_["paradigma"] = eski_terk[k_["id"]]
ozet = {"kayit_sayisi": len(kayitlar), "kosum_sayisi": {"val": sum(1 for k in runs if k[0] == "val"),
        "test": sum(1 for k in runs if k[0] == "test"), "rep": len(rep)}, "capraz_dogrulama": capraz}


def temiz(o):
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: temiz(v) for k, v in o.items()}
    if isinstance(o, list):
        return [temiz(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


json.dump(temiz({"deney_meta": meta, "ozet": ozet, "kayitlar": kayitlar}), open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"{len(kayitlar)} kayıt → {OUT}; koşum val={ozet['kosum_sayisi']['val']} test={ozet['kosum_sayisi']['test']} "
      f"rep={len(rep)}; çapraz doğrulama {len(capraz)} madde")
for c in capraz:
    if "maliyet" in c:
        print(" ", c)
