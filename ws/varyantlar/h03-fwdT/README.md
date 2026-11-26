# h03-fwdT — H03 forward düzeltme (Patrini T̂)
**Ebeveynden farkı (tek cümle):** eğitim kaybı LS-CE(ỹ, p) yerine LS-CE(ỹ, T̂ᵀp) olur; T̂ aynı (koşul, seed) ebeveynin `preds.npz['train_notta']`'sından %97-persentil çapa tahmincisiyle (satır-normalize) kestirilir; LS 0.2 ve reduction="sum" aynı.

- Kod: `kos.py` (+ `../_ortak/kopru_sarmal.py`). Kanca: rakibin global `F`'i vekil modül; vekil `p=softmax(out.float())`,
  `q=(p@T̂).clamp_min(1e-7)`, hedef `(1−ls)·onehot+ls/10`, `−(hedef·log q).sum()`. Isınma da vekille.
- Birebirlik: `birebirlik.py` → `birebirlik.log` (T̂=I ⇒ gerçekçi ve N(0,1) logitte göreli fark ≤1e-5; aşırı logitte fark
  kartın clamp'inden; T̂ tahmincisi oyuncak T'yi 0.009 hatayla geri buluyor).
- Erişim: ebeveyn dizininden yalnız `preds.npz['train_notta']`. **Kehanet T yok** (onaylı değil).
- Koşum: `env/.venv/bin/python varyantlar/h03-fwdT/kos.py --kosul <k> --seed <s> --run-dir {RUN_DIR}`
- Çıktı: `T_hat.npy`; metrikler `T_hat_kosegen_ort`, `T_hat_cevirme_ort5`, `T_gercek_*` ve `T_hat_fro_fark` (değerlendirici),
  `egitim_kaybi_sonlu`, `clamp_orani`, `degisiklik_devrede`, `ece_val_tta2`, `val_kacak_*`.
- Kuyruk: `kuyruk/tur1.jsonl` (duman asym40, ön-uçuş sym40+sym0, 0. geçit asym40 s0–4); geçit sonrası `kuyruk/tur1-h03-kalan.jsonl` (20).
