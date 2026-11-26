"""Deterministik sentetik etiket gürültüsü (CIFAR-10) — konu 2.7, K2.

API:
    noisy, mask = gurultu_uygula(labels, tip, oran, seed, parca)
      labels : int64 temiz etiket vektörü (yalnız train-45k veya gürültülü-val-5k parçası)
      tip    : "sym" | "asym"
      oran   : 0.0, 0.1, 0.2, 0.4 ...
      seed   : gürültü seed'i (= koşum seed'i, 0-4)
      parca  : "train" | "val"  (iki parça bağımsız akışla bozulur)

Konvansiyonlar (data_manifest.md'de beyan edilir):
  * sym  : her sınıf c'de tam k_c = round(oran * n_c) örnek bozulur (oran = gerçekleşen bozulma oranı,
           sınıf başına tam sayı). Hedef etiket gerçek sınıf HARİÇ 9 sınıfa düzgün; varyansı azaltmak için
           hedefler dengeli atanır (k_c örneğin hedefleri 9 sınıf arasında sayıca en fazla 1 farkla,
           rastgele sırayla dağıtılır). Böylece "gerçek sınıfa geri çevirme" yoktur.
  * asym : Patrini ve ark. 2017 CIFAR-10 eşlemesi: truck->automobile (9->1), bird->airplane (2->0),
           deer->horse (4->7), cat<->dog (3<->5). Yalnız bu 5 kaynak sınıfta k_c = round(oran*n_c) örnek
           hedefe çevrilir; diğer 5 sınıf dokunulmaz (toplam gerçekleşen oran = oran * 5/10).
  * oran == 0 -> etiketler aynen, mask tümüyle False.
RNG: numpy PCG64, SeedSequence(entropy=seed, spawn_key=(tip_kodu, oran_yuzde, parca_kodu)) — her
(tip, oran, seed, parça) dörtlüsü bağımsız ve tekrarlanabilir bir akış alır.
"""
import numpy as np

NUM_CLASSES = 10
ASYM_MAP = {9: 1, 2: 0, 4: 7, 3: 5, 5: 3}
_TIP_KODU = {"sym": 1, "asym": 2}
_PARCA_KODU = {"train": 1, "val": 2}


def _rng(tip, oran, seed, parca):
    oran_yuzde = int(round(oran * 100))
    ss = np.random.SeedSequence(entropy=int(seed), spawn_key=(_TIP_KODU[tip], oran_yuzde, _PARCA_KODU[parca]))
    return np.random.Generator(np.random.PCG64(ss))


def gurultu_uygula(labels, tip, oran, seed, parca):
    labels = np.asarray(labels, dtype=np.int64)
    if tip not in _TIP_KODU:
        raise ValueError(f"bilinmeyen tip: {tip}")
    if parca not in _PARCA_KODU:
        raise ValueError(f"bilinmeyen parça: {parca}")
    if not (0.0 <= oran < 1.0):
        raise ValueError("oran [0,1) aralığında olmalı")
    noisy = labels.copy()
    mask = np.zeros(len(labels), dtype=bool)
    if oran == 0:
        return noisy, mask
    rng = _rng(tip, oran, seed, parca)
    for c in range(NUM_CLASSES):  # sabit sınıf sırası -> determinizm
        idx = np.flatnonzero(labels == c)
        if tip == "asym" and c not in ASYM_MAP:
            continue
        k = int(round(oran * len(idx)))
        if k == 0:
            continue
        sec = np.sort(rng.choice(idx, size=k, replace=False))
        if tip == "asym":
            hedef = np.full(k, ASYM_MAP[c], dtype=np.int64)
        else:
            digerleri = np.array([j for j in range(NUM_CLASSES) if j != c], dtype=np.int64)
            # dengeli atama: digerleri'nin rastgele bir permütasyonu tekrarlanır, sonra karıştırılır
            hedef = np.resize(rng.permutation(digerleri), k)
            hedef = rng.permutation(hedef)
        noisy[sec] = hedef
        mask[sec] = True
    assert np.array_equal(mask, noisy != labels)
    return noisy, mask


def gecis_matrisi(clean, noisy, num_classes=NUM_CLASSES):
    """Satır-normalize gerçekleşen geçiş matrisi T[i,j] = P(noisy=j | clean=i) ve ham sayılar."""
    C = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(C, (np.asarray(clean), np.asarray(noisy)), 1)
    return C / C.sum(1, keepdims=True), C


def beklenen_matris(tip, oran, num_classes=NUM_CLASSES):
    T = np.eye(num_classes)
    if oran == 0:
        return T
    if tip == "sym":
        T = np.full((num_classes, num_classes), oran / (num_classes - 1))
        np.fill_diagonal(T, 1 - oran)
    else:
        for s, t in ASYM_MAP.items():
            T[s, s] = 1 - oran
            T[s, t] = oran
    return T


KOSULLAR = [("sym", 0.0), ("sym", 0.1), ("sym", 0.2), ("sym", 0.4), ("asym", 0.2), ("asym", 0.4)]
SEEDLER = [0, 1, 2, 3, 4]


def kosul_adi(tip, oran):
    return f"{tip}{int(round(oran * 100))}"
