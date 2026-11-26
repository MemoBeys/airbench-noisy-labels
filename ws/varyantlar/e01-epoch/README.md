# e01-epoch — E01 epoch taraması (ölçüm kartı; makale için sonradan eklendi —
**Ebeveynden farkı (tek cümle):** rakipteki `total_train_steps = ceil(8 * len(train_loader))` (`airbench94_muon.py:352`) gerçek koşumda `ceil(E * len(train_loader))` olur (E ∈ {16, 32}); kaynak metin bellekte tek eşleşmeli replace + assert ile değiştirilip derlenir, disk değişmez; ısınma 8 epoch kalır.

- Kart: `hipotezler/E01.md` (ön-kayıt, koşumlardan önce). Test açıldıktan sonra yapılan val-only mekanizma ölçümü.
- Kod: `kos.py` (+ ortak `../_ortak/kopru_sarmal.py`; `scripts/rakip_kos.py` ve `rakip/` değişmez).
- Birebirlik: `birebirlik.py` → `birebirlik.log` (E=8: kaynak bayt-bayt aynı, derlenen kod == runpy kodu; E=16/32: tek satır, yalnız `main` kod nesnesi farklı). Val birebirlik: `runs/20261009-065815_duman-e01-ep8-sym40_s0` 0.8736 (baseline-sym40 s0–4: 0.8726–0.8752).
- Koşum: `env/.venv/bin/python varyantlar/e01-epoch/kos.py --epoch <8|16|32> --kosul <sym0|sym20|sym40|asym20|asym40> --seed <s> --run-dir {RUN_DIR}`
- Ek metrikler: `e01_epoch`, `e01_literal_eslesme` (=1), `e01_kaynak_ozdes` (E=8'de 1), `degisiklik_devrede` (E≠8 ve adim_sayisi=22·E ve epoch_sayisi=E), ortak `ece_val_tta2`, `val_kacak_*`, `surec_duvar_sn`, `ebeveyn_run_id`. `kosum_bilgi.json`: `e01_hedef_dizi`, `e01_yeni_dizi`, `e01_disk_sha256`, `e01_derlenen_sha256`.
- Kuyruk üretici: `kuyruk_uret.py` (`--yaz-beklenti`, `--yaz-kuyruk`). Kuyruk `kuyruk/e01.jsonl` (30 satır: aşama 1 `e01-ep16-sym40` s0, aşama 2 `e01-ep32-sym0` s0, aşama 3 kalan 28) + `kuyruk/e01.beklenti.json`; foreground `kuyruk/e01-fg.beklenti.json` (`duman-e01-ep8-sym40`, `duman-e01-ep16-sym40`).
