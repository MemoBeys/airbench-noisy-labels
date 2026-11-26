"""F3 — asym40 test sınıf kırılımı (baseline/H02/H04): (a) sınıf doğruluğu, (b) kaynak→hedef kaçak oranı. ort ± std, n=5."""
from _ortak import E, yaz

AD = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
KAYNAK = {2, 3, 4, 5, 9}
YON = [("baseline", -0.24), ("H02", 0.0), ("H04", 0.24)]
r1, r2, ids = [], [], []
# kaynak sınıflar önce (bird, deer, truck, cat, dog), sonra dokunulmamışlar
SIRA = [2, 4, 9, 3, 5, 0, 1, 6, 7, 8]  # tur 1: kedi↔köpek takas çifti yan yana (x=3,4) ve gölgeli
for xi, c in enumerate(SIRA):
    for y, off in YON:
        a = E(f"A-TEST-{y}-asym40-test_sinif_{c}_acc"); ids.append(a["id"])
        r1.append([y, round(xi + (0.6 if xi >= 5 else 0) + off, 3), a["ort"], a["std"]])
yaz("f3_sinif", ["yontem", "x", "ort", "std"], r1, ids)
CIFT = ["truck>automobile", "bird>airplane", "deer>horse", "cat>dog", "dog>cat"]
ids = []
for xi, p in enumerate(CIFT):
    for y, off in YON:
        a = E(f"A-TEST-{y}-asym40-test_kacak_{p}"); ids.append(a["id"])
        r2.append([y, round(xi + off, 3), a["ort"], a["std"]])
yaz("f3_kacak", ["yontem", "x", "ort", "std"], r2, ids)
