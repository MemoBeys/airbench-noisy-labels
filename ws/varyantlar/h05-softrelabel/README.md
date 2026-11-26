# h05-softrelabel — H05 yumuşak yeniden etiketleme
**Ebeveynden (h02-relabel) farkı (tek cümle):** eğitim hedefi öğretmenin argmax'ı yerine öğretmenin kendisi `q` = aynı (koşul, seed) baseline
`preds.npz['train_tta2']` (float32, satır-normalize); rakibin kaybı aynen `F.cross_entropy(·, label_smoothing=0.2, reduction="sum")`, etkin hedef 0.8q+0.02.

- Kod: `kos.py` (+ `../_ortak/kopru_sarmal.py`). Gerçek koşumda train yükleyicisinin `labels`'ı indeks taşıyıcı (`arange(45000)`); yükleyici sınıfı
  `__iter__`'i saran alt sınıfa çevrilir: `KANAL["soft"]=SOFT[idx]`, `(img, HARD[idx])` verilir. Rakibin `F`'i vekil: kanal doluysa olasılık hedefli
  orijinal `F.cross_entropy`, boşsa (ısınma) olduğu gibi geçer. HARD = H02 relabel (assert).
- Erişim: ebeveyn (baseline) dizininden yalnız `preds.npz['train_tta2']` (sha256 `kosum_bilgi.json`). Temiz etiket yalnız değerlendiricide.
- Ek metrikler: `degisiklik_devrede` (yumuşak yol = adim_sayisi kez + 1 yükleyici), `yumusak_kayip_cagri`, `hedef_entropi_ort`,
  `ogrenci_ogretmen_argmax_uyusmazligi` (öğrenci train_tta2 argmax ≠ HARD), `hedef_argmax_degisen_oran`, `hedef_argmax_gercek_gurultu_orani`,
  `ogretmen_bozdugu_n`, `ogretmen_bozdugu_ogrenci_dogru` (sym0'da ayrıca `sym0_bozulan_313_ogrenci_dogru`), `ogretmen_duzelttigi_*`,
  `ece_val_tta2`, `val_kacak_*`. `ebeveyn_run_id` = h02-relabel koşumu, `ogretmen_run_id` = baseline koşumu. (Sarmalayıcının stdout satırındaki
  "ebeveyn=" alanı öğretmen dizinini gösterir; metrics.json'daki değer esastır.) `relabel_*` anahtarları bilerek kullanılmadı (D01 kuralıyla çakışmasın).
- Birebirlik: `birebirlik.py` → `birebirlik.log`: onehot(HARD) ile vekil kayıp = H02 yolu (cuda fp16 bit-bit, cpu fp32 1.8e-7); yükleyici HARD dizisi
  = H02 etiket dizisi (aynı RNG, 22 batch); yumuşak kayıp = Σ−(0.8q+0.02)·logp; kanal boşken vekil = orijinal. SONUÇ: BİREBİR.
- Koşum: `env/.venv/bin/python varyantlar/h05-softrelabel/kos.py --kosul <k> --seed <s> --run-dir {RUN_DIR}`; duman/ön-uçuş zaman sınırı 2.5 dk
  (kart 0a: 150 s), tam 10 dk.
- Foreground duman (damgasız, `env/smoke/k4-tur2/`): sym40 s0 0.8878 (74.8 s), sym0 s0 0.9324 (75.5 s).
- Kuyruk: `kuyruk/tur2.jsonl` (duman sym40, ön-uçuş sym0, geçit sym0+sym40 s0–4); geçit sonrası `kuyruk/tur2-h05-kalan.jsonl` (15).
