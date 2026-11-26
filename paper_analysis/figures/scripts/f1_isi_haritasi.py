"""F1 — gürültü koşulu × yöntem Δ haritası (Faz 5 tur 1 düzeltmesi,.
(a) test: Baseline/H02/H04 × 5 koşul + GO; hücre metni = test doğruluğu [%] ve Δ [puan].
(b) val: H01..H05 × 5 koşul + GO; hücre metni = Δ [puan]; ölçülmeyen hücre 'n/a'.
TEK YILDIZ/RENK TANIMI (her panelde aynı; Kurulum §İstatistik ile birebir): eşleştirilmiş t VE Welch t'nin p'si ikisi de < .05.
  Koşul hücreleri Holm düzeltmeli; aile = satırdaki ölçülmüş koşullar (H02/H04/H01: 5; H05: 2; H03: 1 = düzeltmesiz).
  GO hücreleri (birincil uç nokta) DÜZELTMESİZ (tur 2 YK-5: önceki sürüm GO'ya panel-içi Holm uyguluyordu; karar değişmedi, assert'li).
  Kaynak: C-{VAL,TEST}-{H02,H04}vbaseline-<k> (p_*_holm5), H01K-<k>, CH-VAL-{H03,H05}vbaseline-<k>, C-{VAL,TEST}-<y>vbaseline-GO (p_es, p_W).
Renk yalnız anlamlı hücrede ve sabit iki ton (renk=+1 anlamlı artış, −1 anlamlı düşüş); anlamsız hücre beyaz (renk=0)."""
from _ortak import E, KOS, yaz, hu

SUT = KOS + ["GO"]
XP = [0, 1, 2, 3, 4, 5.2]  # GO sütunu görsel boşlukla ayrılır


def kaynak(kume, y, k):
    """Tekleştirilmiş anlamlılık kaydı (id, anlamlı mı)."""
    if k == "GO":
        i = f"C-{kume}-{y}vbaseline-GO"
        c = E(i)
        a = bool(c["p_es"] < .05 and c["p_W"] < .05)
        ch = E(f"CH-{kume}-GO-{y}vbaseline")  # eski (panel-içi Holm) karar: değişmediğini doğrula
        assert a == bool(ch["p_es_holm"] < .05 and ch["p_W_holm"] < .05), i
        return i, a
    elif y in ("H02", "H04"):
        i = f"C-{kume}-{y}vbaseline-{k}"
        c = E(i)
        assert c["p_es_holm5"] is not None
        return i, bool(c["p_es_holm5"] < .05 and c["p_W_holm5"] < .05)
    elif y == "H01":
        i = f"H01K-{k}"
    else:
        i = f"CH-VAL-{y}vbaseline-{k}"
    return i, bool(E(i)["anlamli"])


def dlab(d, anl):
    s = hu(abs(d), 2)
    s = ("+" if d > 0 else ("-" if d < 0 else "")) + s
    return "$" + s + ("^{\\ast}" if anl else "") + "$"


def renk(d, anl):
    return (1 if d > 0 else -1) if anl else 0


# (a) test
rows, ids = [], []
for yi, y in enumerate(["baseline", "H02", "H04"]):
    for xi, k in enumerate(SUT):
        a = E(f"A-TEST-{y}-{k}-acc"); ids.append(a["id"])
        if y == "baseline":
            d, lab, r = 0.0, "ref.", 0
        else:
            c = E(f"C-TEST-{y}vbaseline-{k}"); ids.append(c["id"])
            si, anl = kaynak("TEST", y, k); ids.append(si)
            assert E(si)["deger"] == c["deger"]
            d, lab, r = c["deger"], dlab(c["deger"], anl), renk(c["deger"], anl)
        rows.append([XP[xi], 2 - yi, round(d, 3), hu(a['ort'], 2), lab, r])
yaz("f1_test", ["x", "y", "d", "acc", "dlab", "renk"], rows, ids)

# (b) val Δ
rows, ids = [], []
YV = ["H01", "H02", "H03", "H04", "H05"]
for yi, y in enumerate(YV):
    for xi, k in enumerate(SUT):
        i = f"C-VAL-{y}vbaseline-{k}"
        try:
            c = E(i)
        except KeyError:
            rows.append([XP[xi], len(YV) - 1 - yi, 0, 1, "n/a", 9]); continue  # 9 = ölçülmedi (gri)
        si, anl = kaynak("VAL", y, k)
        assert abs(E(si)["deger"] - c["deger"]) < 1e-9, (si, i)
        ids += [i, si]
        rows.append([XP[xi], len(YV) - 1 - yi, round(c["deger"], 3), 0, dlab(c["deger"], anl), renk(c["deger"], anl)])
yaz("f1_val", ["x", "y", "d", "na", "dlab", "renk"], rows, ids)
