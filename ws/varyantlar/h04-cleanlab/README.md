# h04-cleanlab — H04 cleanlab K=4 OOS temizleme + yeniden eğitim
**Ebeveynden farkı (tek cümle):** son eğitim kümesi train45k'nın tamamı değil, `find_label_issues(train_noisy, P_oos)` (K=4 katlı OOS TTA2,
`prune_by_noise_rate`, cleanlab 2.9.0 varsayılanları, `n_jobs=1`) tarafından işaretlenmeyen örneklerdir; reçete epoch-bazlı (adım = 8·floor(n_kalan/2000)).

- Kod: `kos.py` (+ `../_ortak/kopru_sarmal.py`). Tek süreç, derleme paylaşımlı: ısınma → 4 kat eğitimi (RNG 10000+10·seed+k; köprü yükleyicisi kat
  alt kümesine indirgenir; tutulan katta rakibin `infer(model, ·, 2)`'si) → cleanlab (CPU) → RNG=seed → son eğitim (köprünün kayıt yolu).
- Kayıt yalıtımı: kat koşumlarında köprünün `print_training_details`/`evaluate`'i devre dışı (kat val değerlendirmesi yapılmaz); kat kayıtları
  `<run>/katlar/k<k>.json`; `metrics.json`/`egri.json`/`preds.npz` (train_* tam 45k) yalnız son eğitimden. `progress.json` kat fazında
  `{"faz":"kat<k>","adim","loss"}` (NaN canlı kuralına girer), son eğitimde köprünün kendisi.
- Kat içi denetim: her epoch son batch kaybı sonlu; tutulan katta gürültülü-etiket doğruluğu ≥ 0.2 → aksi halde istisna (rc≠0).
- Erişim: yöntem yolu yalnız `train_noisy` ve kendi kat tahminleri; temiz etiket/maske yalnız `son_islem` (değerlendirici).
- Kayıtlar: `katlar.npz` (kat int8, bayrak bool; atama sha256 `kosum_bilgi.json`), `preds.npz['train_oos_tta2']` (float32 P_oos),
  `kosum_bilgi.json → cleanlab` (imza varsayılanları, confident joint, sınıf başına bayrak).
- Ek metrikler: `cl_bayrak_sayisi/orani`, `n_kalan`, `beklenen_adim_sayisi`, `cl_precision/recall`, `kalan_gercek_gurultu_orani`,
  `atilan_gercek_gurultu_orani`, `atilan_gercek_gurultulu_sayisi`, `atilan_dogru_etiketli_sayisi`, `kat_oos_noisy_acc_ort`,
  `kat_egitim_sure_sn_toplam`, `toplam_algoritmik_egitim_sn`, `cleanlab_sn`, `kat_reset_ok`, `degisiklik_devrede`. `egitim_sure_sn` = son eğitim.
- Birebirlik: `birebirlik.py` → `birebirlik.log` (i) boş bayrak = köprü yükleyicisi bit-bit, 176 adım; (ii) katlar; (iii) reset (koşum içinde,
  duman sonucu eklendi); (iv) gözlem vekili bit-bit; (v) cleanlab imzası. Not: kartın listelediği `low_memory=False` cleanlab 2.9.0 imzasında yok.
- Koşum: `env/.venv/bin/python varyantlar/h04-cleanlab/kos.py --kosul <k> --seed <s> --run-dir {RUN_DIR}`; zaman sınırı 5 dk (kart 0a: 300 s).
- Foreground duman (damgasız, `env/smoke/k4-tur2/`): sym40 s0 0.8858 (142.8 s), sym0 s0 0.9342 (156.0 s).
- Kuyruk: `kuyruk/tur2.jsonl` (duman sym40, ön-uçuş sym0, geçit sym40 s0–4); geçit sonrası `kuyruk/tur2-h04-kalan.jsonl` (20).
