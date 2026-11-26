"""F4 — maliyet–doğruluk: x = algoritmik eğitim süresinin baseline'a oranı (4 GO koşulu ort.; H04 yatay çubuk = koşul min–max),
y = GO doğruluğu ort ± %95 GA. Test ve val: baseline/H02/H04 (H01 maliyeti baseline ile aynı, F1b ve T5te; H03/H05 GO ölçülmedi)."""
from _ortak import E, ga95, yaz

KAT = {"baseline": (1.0, 0.0, 0.0), "H01": (1.0, 0.0, 0.0)}
for y in ["H02", "H04"]:
    m = E(f"MAL-{y}-GO-kat"); KAT[y] = (m["deger"], m["deger"] - m["aralik"][0], m["aralik"][1] - m["deger"])
rows, ids = [], [f"MAL-H02-GO-kat", "MAL-H04-GO-kat"]
for kume, ys in (("TEST", ["baseline", "H02", "H04"]), ("VAL", ["baseline", "H02", "H04"])):
    for y in ys:
        a = E(f"A-{kume}-{y}-GO-acc"); ids.append(a["id"])
        k, el, eu = KAT[y]
        rows.append([kume.lower(), y, k, round(el, 3), round(eu, 3), a["ort"], round(ga95(a["seed_degerleri"]), 4)])
yaz("f4_maliyet", ["kume", "yontem", "kat", "kat_alt", "kat_ust", "go", "ga"], rows, ids)
