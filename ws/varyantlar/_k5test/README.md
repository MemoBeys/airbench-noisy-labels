# _k5test — K5 test koşumları (test BİR KEZ)

**Val koşumlarından farkı (tek cümle):** eğitim kodu aynı ve değiştirilmeden çağrılıyor (`rakip_kos.py`, `h02-relabel/kos.py`,
`h04-cleanlab/kos.py`). Fark şu: bir (yöntem, koşul) için 5 seed tek süreçte ardışık koşuyor (model bir kez derleniyor,
ısınma yalnız ilk seed'de yapılıyor, seed ısınmadan hemen sonra yeniden bağlanıyor) ve eğitimden sonra aynı modelle resmî
test10k'da TTA2 değerlendirmesi yapılıyor.

asym20, asym40} × s0–4 = 75 değerlendirme.

## Dosyalar
- `k5_kos.py`: grup sürücüsü (GPU). Süreç düzeyindeki değişiklikler ve gerekçeleri docstring'de.
- `ayristir.py`: grup içindeki `s<S>/` sonucunu seed bazlı run dizinine kopyalıyor (CPU, <1 s). Damgayı kosum.py yazıyor.
- `k5_kuyruk_uret.py`: `val_referans.json`, `kuyruk/k5-test.beklenti.json` ve `kuyruk/k5-test.jsonl` dosyalarını üretiyor.
  Yalnız val koşumlarını okuyor.
- `val_referans.json`: val koşumlarının (s0–4) ortalaması, std'si ve run id'leri. Ebeveyn ve `val_z_valref` için kullanılıyor.

## kosum.py ile uyum (tasarım)
Kuyrukta (yöntem, koşul) başına 1 GPU satırı var: `grup-<y>-<k>-test`, seed etiketi `0-4`. Bu satırı hemen 5 CPU satırı
izliyor: `<y>-<k>-test`, seed 0..4, ebeveyn = aynı seed'in VAL koşumu. Toplam 15 + 75 = 90 satır, tek aşama (3).
- Grup dizininde: `s<S>/` (köprü çıktıları + `metrics.json` [test_* dahil] + `preds_test.npz` + `K5_TAMAM.json`),
  `progress.json` (aktif seed'in aynası; `--kural` bunu okuyor), `metrics.json` (yalnız grup özeti, test_*/val_* yok),
  `k5_grup.json`.
- `ayristir.py` kardeş dizinler arasında `config.varyant == grup-<y>-<k>-test` olan ve `s<S>/K5_TAMAM.json` taşıyan
  dizini arıyor. Tam olarak bir tane bulunmalı: 0 bulunursa rc 2, birden fazla bulunursa rc 3 ("test iki kez"; kuru
  koşuda sınandı). `leaderboard.py` ve `beklenti_kontrol.py` dosyaları seed bazlı `*-test` dizinlerinden okuyor.
- Bir seed çökerse sürücü sonraki seed'e geçiyor ve grup rc=1 ile bitiyor. Tamamlanan seed'ler geçerli kalıyor.
  Eksik seed'ler için `<ad>-tekrar` kuyruğu yalnız o seed'lerle (`--seedler`) koşulmalı; test o seed'lerde henüz görülmedi.
- Test kilidi: eğitim sırasında köprünün `korumali_load` kilidi açık. test.pt yalnız değerlendiricide, sha256'sı
  manifestle doğrulandıktan sonra, rakibin özgün `CifarLoader(train=False)` sınıfıyla yükleniyor.

## Kuru koşular (2026-10-09, `env/smoke/k5-kuru/`, kosum.py ile, WS/runs dışında; test.pt süreç boyunca YASAK)
Test yolunun kodu val5k ile çağrıldı (`--kuru-val`). Her seed'de `test_acc == val_acc`, `test_acc_notta == val_acc_notta`
ve `test_sinif_c == val_sinif_c` birebir eşit çıktı (aynı model, aynı veri, aynı fonksiyon).

| grup | seed sırası | val_acc (kuru) | val koşumları (aynı seed) | not |
|---|---|---|---|---|
| baseline sym40 | 0,1 | 0.8730, 0.8804 | 0.8726, 0.8750 | |
| baseline sym40 | 1,0,2,3 | 0.8804, 0.8730, 0.8758, 0.8742 | 0.8750, 0.8726, 0.8736, 0.8752 | ısınmalı ve ısınmasız seed'ler BİT-BİT aynı |
| h02-relabel sym40 | 0,1 | 0.8960, 0.8974 | 0.8970, 0.8966 | öğretmen = baseline VAL koşumu |
| h04-cleanlab sym40 | 0,1 | 0.8858, 0.8938 | 0.8922, 0.8938 | s1 val ile bit-bit aynı; s0 tur-2 foreground dumanıyla (0.8858) bit-bit aynı |

Baseline sym40 kuru ortalaması 0.8759 ± 0.0033 (n=4), val 0.8743 ± 0.0012 (n=5). Welch t ≈ 0.9, kayma yok.
Tek başına aralık dışında kalan s1 değerinin (0.8804) ısınma atlamasından gelmediği gösterildi: aynı seed ısınmalı da
ısınmasız da 0.8804 veriyor. Değer, taze seed RNG akışının farklı bir çekilişi. Val koşumunda gerçek koşumdan önce
ısınmanın RNG tüketimi vardı. H04 kat/son eğitim seed'leri açıkça bağlandığı için H04 yolu val ile aynı hesaplama.
Grup içinde süreç başına tek cudnn algoritma seçimi geçerli (sonuclar/teshis-determinizm.md). Makalede şöyle beyan
edilmeli: test modelleri, val modelleriyle aynı protokolün bağımsız çekilişleri.

**Kuru koşuda bulunan ve düzeltilen hata:** ilk sürüm, seed'ler arasında rakip ad alanını geri yüklerken anlık görüntüde
olmayan anahtarları siliyordu. Dynamo'nun eklediği `__builtins_dict___N`/`__compiled_fn_N` girdileri de siliniyordu.
Sonuç: 2. seed'de koruma KeyError verdi, `cache_size_limit` (8) aşıldı ve forward eager'a düştü (egitim 35.6 s, tepe
3.46 GB, val 0.8786). Kanıt `env/smoke/k5-kuru/gecersiz/` altında. Düzeltme: yalnız anlık görüntüdeki adlar geri
yükleniyor. Ek koruma olarak `cache_size_limit=32` (val süreçleri ≤7 girdi kullanıyor, sayısal yolu değiştirmez) ve
forward girdi sayısı sınıra ulaşırsa seed test'e sokulmadan hata veriliyor. Düzeltmeden sonra 2.+ seed'lerde yeni graf
sayısı 0, forward girdisi 7.

## Süre (kuru koşudan ölçülen)
seed başına: baseline/H02 ilk seed ≈72 s, sonrakiler ≈34.5 s; H04 sym40 ilk ≈143 s, sonrakiler ≈104 s.
Grup başına: baseline/H02 ≈3.5 dk, H04 ≈9.5–10 dk. Kuyruk toplamı ≈85 dk ≈ 1.41 GPU-sa (75 ayrı süreç olsaydı ≈2.05).
Kuru koşuların harcaması ≈ 0.21 GPU-sa.

## Koşum (yazarlar)
```
env/.venv/bin/python <SK>/kuyruk.py --kok WS kos k5-test --kademeli          # Kanal 1 (bg)
env/.venv/bin/python <SK>/kuyruk.py --kok WS izle k5-test --aralik 5 --asili-sn 600   # Kanal 2 (Monitor, persistent)
env/.venv/bin/python <SK>/beklenti_kontrol.py --kok WS --kuyruk k5-test --asama 3     # bitince elle (tek aşama)
```
