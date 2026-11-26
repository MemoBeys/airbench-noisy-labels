# h02-relabel — H02 2-geçişli sert yeniden etiketleme
**Ebeveynden farkı (tek cümle):** gerçek koşumun train yükleyicisine `train_noisy` yerine, aynı (koşul, seed) ebeveyn koşumunun `preds.npz['train_tta2']` argmax'ı verilir; reçete, seed, 45k veri, 176 adım, val_noisy aynı.

- Kod: `kos.py` (+ `../_ortak/kopru_sarmal.py`). Kanca: `G["main"]` sarmalanır, yalnız gerçek koşumda köprünün `CifarLoaderKopru`'su
  çağrıldıktan sonra train yükleyicisinin `labels`'ı değiştirilir (önce köprünün `train_noisy` verdiği `assert` edilir). Isınma aynen.
- Erişim: ebeveyn dizininden yalnız `preds.npz['train_tta2']` (sha256 `kosum_bilgi.json`'da). Temiz etiket/maske yalnız
  değerlendiricide (köprünün kendi değerlendiricisi + eğitim sonrası `relabel_gercek_gurultu_orani`).
- Koşum: `env/.venv/bin/python varyantlar/h02-relabel/kos.py --kosul <k> --seed <s> --run-dir {RUN_DIR}`
- Ek metrikler: `relabel_degisen_oran` (yalnız relabel vs train_noisy), `relabel_gercek_gurultu_orani` (değerlendirici),
  `degisiklik_devrede`, `ece_val_tta2`, `val_kacak_*`. Not: `train_fit_*` köprü tanımıyla ORİJİNAL `train_noisy`'ye göredir.
- Kuyruk: `kuyruk/tur1.jsonl` (duman sym40, ön-uçuş asym40+sym0, 0. geçit sym40 s0–4); geçit sonrası `kuyruk/tur1-h02-kalan.jsonl` (20).
