# h01-ls0 — H01 LS=0 ablasyonu
**Ebeveynden farkı (tek cümle):** rakibin eğitim kaybı `F.cross_entropy(..., label_smoothing=0.2, reduction="sum")` `label_smoothing=0.0` ile çağrılır (rakibin global `F` adı, yalnız `cross_entropy`'si değişen bir `torch.nn.functional` modül kopyasıyla değiştirilir; ısınma dahil).

- Kod: `kos.py` (+ ortak `../_ortak/kopru_sarmal.py`; `scripts/rakip_kos.py` ve `rakip/` değişmez).
- Birebirlik: `birebirlik.py` → `birebirlik.log` (vekil LS=0.2 ⇒ kayıp+gradyan orijinalle bit-bit aynı; GPU fp16 ve CPU).
- Koşum: `env/.venv/bin/python varyantlar/h01-ls0/kos.py --kosul <sym0|sym20|sym40|asym20|asym40> --seed <0-4> --run-dir {RUN_DIR}`
- Ek metrikler: `ls_egitim`, `kayip_vekili_cagri` (=352: 2×176), `degisiklik_devrede`, `ece_val_tta2`, `val_kacak_*`, `surec_duvar_sn`, `ebeveyn_run_id`.
  `kosum_bilgi.json`: `ls_egitim 0.0`, `ls_izleme_kaybi 0.2` (progress.json kaybı köprüde LS 0.2, yalnız izleme).
- Varyant adları: `h01-ls0-<kosul>` (tam), `duman-h01-ls0-sym40`, `onucus-h01-ls0-{asym40,sym0}`. Kuyruk: `kuyruk/tur1.jsonl`.
