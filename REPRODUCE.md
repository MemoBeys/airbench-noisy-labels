# From paper item to command and expected value

All commands from the repository root after the quick start in `README.md`. `verify.py` checks every row automatically.

| Paper item | Produced by | Checked against |
|---|---|---|
| Tables 1–7 (main text) | `paper_analysis/evidence/scripts/build_evidence.py` → `build_tables.py` → `paper_analysis/evidence/tables/*.tex` | `expected/paper_tables.tex` via `tablo_karsilastir.py` |
| Appendix B tables (B1, B2) | `paper_analysis/analiz/stats_audit.py` → `ek_tamamlayici.py` | `expected/paper_tables.tex` |
| Appendix D table (CIFAR-10N pilot) | `paper_analysis/analiz/n01_tahlil.py` and `stats_audit.py` §9c | `expected/n01_sonuc.json`, claims below |
| Figure 1 (overview) | `analiz/hero_veri.py` → `figures/scripts/f0_hero.py tr|en` | `expected/fig_f0_hero.json` |
| Figures 2–8 data | `paper_analysis/figures/scripts/f1…f6*.py` (+ `ws/scripts/nitel_panel.py` for the image panel) | `expected/fig_*.dat` |
| Every number quoted in the text | `paper_analysis/analiz/stats_audit.py` | `expected/claims.json` (204 claims) |
| Runs | `run/queues/paper_runs.tsv` (one line per run: variant, seed, parent, command) | Zenodo archive `runs/` |

## Claims checked by `stats_audit.py` (location → text as printed in the paper)

| Location | Printed text (truncated) |
|---|---|
| T1 bu çalışma TTA2 | `93.92\,$\pm$\,0.14` |
| T1 bu çalışma TTA'sız | `93.11\,$\pm$\,0.17` |
| T1 iç çıpa val | `93.56\,$\pm$\,0.23` |
| T1 iç çıpa test | `93.75\,$\pm$\,0.16` |
| Rep. metin: 94.01'in altında | `0.09 puan altında` |
| T3 val T sym0 | `93.56\,$\pm$\,0.23` |
| T3 val T sym20 | `91.06\,$\pm$\,0.31` |
| T3 val T sym40 | `87.43\,$\pm$\,0.12` |
| T3 val T asym20 | `91.39\,$\pm$\,0.35` |
| T3 val T asym40 | `85.97\,$\pm$\,0.80` |
| T3 val T GO | `88.96\,$\pm$\,0.26` |
| T3 val H02 sym0 doğr | `93.15\,$\pm$\,0.26` |
| T3 val H02 sym0 Δ | `$-$0.41` |
| T3 val H02 sym0 p | `0.104` |
| T3 val H02 sym20 doğr | `91.79\,$\pm$\,0.09` |
| T3 val H02 sym20 Δ | `$+$0.72` |
| T3 val H02 sym20 p | `0.028` |
| T3 val H02 sym40 doğr | `89.58\,$\pm$\,0.11` |
| T3 val H02 sym40 Δ | `$+$2.15` |
| T3 val H02 sym40 p | `$<$0.001` |
| T3 val H02 asym20 doğr | `91.93\,$\pm$\,0.31` |
| T3 val H02 asym20 Δ | `$+$0.54` |
| T3 val H02 asym20 p | `0.104` |
| T3 val H02 asym40 doğr | `87.87\,$\pm$\,0.65` |
| T3 val H02 asym40 Δ | `$+$1.90` |
| T3 val H02 asym40 p | `0.015` |
| T3 val H02 GO doğr | `90.29\,$\pm$\,0.23` |
| T3 val H02 GO Δ | `$+$1.33` |
| T3 val H02 GO p | `$<$0.001` |
| T3 val H04 sym0 doğr | `93.28\,$\pm$\,0.26` |
| T3 val H04 sym0 Δ | `$-$0.28` |
| T3 val H04 sym0 p | `0.259` |
| T3 val H04 sym20 doğr | `91.57\,$\pm$\,0.15` |
| T3 val H04 sym20 Δ | `$+$0.51` |
| T3 val H04 sym20 p | `0.107` |
| T3 val H04 sym40 doğr | `89.29\,$\pm$\,0.19` |
| T3 val H04 sym40 Δ | `$+$1.86` |
| T3 val H04 sym40 p | `$<$0.001` |
| T3 val H04 asym20 doğr | `91.81\,$\pm$\,0.22` |
| T3 val H04 asym20 Δ | `$+$0.42` |
| T3 val H04 asym20 p | `0.152` |
| T3 val H04 asym40 doğr | `88.05\,$\pm$\,0.37` |
| T3 val H04 asym40 Δ | `$+$2.08` |
| T3 val H04 asym40 p | `0.017` |
| T3 val H04 GO doğr | `90.18\,$\pm$\,0.08` |
| T3 val H04 GO Δ | `$+$1.22` |
| T3 val H04 GO p | `$<$0.001` |
| T3 test T sym0 | `93.75\,$\pm$\,0.16` |
| T3 test T sym20 | `91.18\,$\pm$\,0.29` |
| T3 test T sym40 | `88.10\,$\pm$\,0.20` |
| T3 test T asym20 | `91.72\,$\pm$\,0.13` |
| T3 test T asym40 | `85.78\,$\pm$\,0.36` |
| T3 test T GO | `89.20\,$\pm$\,0.14` |
| T3 test H02 sym0 doğr | `93.42\,$\pm$\,0.11` |
| T3 test H02 sym0 Δ | `$-$0.33` |
| T3 test H02 sym0 p | `0.007` |
| T3 test H02 sym20 doğr | `92.28\,$\pm$\,0.04` |
| T3 test H02 sym20 Δ | `$+$1.10` |
| T3 test H02 sym20 p | `0.004` |
| T3 test H02 sym40 doğr | `90.17\,$\pm$\,0.16` |
| T3 test H02 sym40 Δ | `$+$2.07` |
| T3 test H02 sym40 p | `$<$0.001` |
| T3 test H02 asym20 doğr | `92.27\,$\pm$\,0.05` |
| T3 test H02 asym20 Δ | `$+$0.55` |
| T3 test H02 asym20 p | `0.004` |
| T3 test H02 asym40 doğr | `88.21\,$\pm$\,0.44` |
| T3 test H02 asym40 Δ | `$+$2.43` |
| T3 test H02 asym40 p | `0.001` |
| T3 test H02 GO doğr | `90.73\,$\pm$\,0.15` |
| T3 test H02 GO Δ | `$+$1.54` |
| T3 test H02 GO p | `$<$0.001` |
| T3 test H04 sym0 doğr | `93.64\,$\pm$\,0.16` |
| T3 test H04 sym0 Δ | `$-$0.11` |
| T3 test H04 sym0 p | `0.318` |
| T3 test H04 sym20 doğr | `91.87\,$\pm$\,0.12` |
| T3 test H04 sym20 Δ | `$+$0.69` |
| T3 test H04 sym20 p | `0.026` |
| T3 test H04 sym40 doğr | `89.55\,$\pm$\,0.17` |
| T3 test H04 sym40 Δ | `$+$1.44` |
| T3 test H04 sym40 p | `0.002` |
| T3 test H04 asym20 doğr | `92.15\,$\pm$\,0.12` |
| T3 test H04 asym20 Δ | `$+$0.44` |
| T3 test H04 asym20 p | `0.014` |
| T3 test H04 asym40 doğr | `88.41\,$\pm$\,0.53` |
| T3 test H04 asym40 Δ | `$+$2.63` |
| T3 test H04 asym40 p | `0.003` |
| T3 test H04 GO doğr | `90.49\,$\pm$\,0.16` |
| T3 test H04 GO Δ | `$+$1.30` |
| T3 test H04 GO p | `$<$0.001` |
| Metin test GO GA H02 (t) | `[+1.26, +1.82]` |
| Metin test GO GA H04 (t) | `[+1.02, +1.58]` |
| Metin val H04−H02 GO | `$-0.11$, $p=0.40$/$0.36$` |
| Metin test H04−H02 GO | `0.24 puan altında kalır ([$-0.40$, $-0.07$], $p_\mathrm{eş}=0.016$, $p_\mathrm{W}=0.042$)` |
| Metin test H04−H02 sym20/sym40 | `sym20 $-0.41$, sym40 $-0.62$` |
| Metin test H04−H02 asym40 | `(+0.20, anlamsız)` |
| T5 ablasyon H04vH02 Δsym0 val/test | `$+$0.13 & $+$0.22` |
| T2 8ep sym0 | `93.56\,$\pm$\,0.23` |
| T2 8ep gap sym40 | `6.13\,$\pm$\,0.11` |
| T2 8ep gap asym40 | `7.59\,$\pm$\,0.37` |
| T2 8ep mu sym40 | `5.46\,$\pm$\,0.13` |
| T2 8ep mu asym40 | `33.63\,$\pm$\,1.02` |
| T2 8ep süre sym40 | `25.2` |
| T2 16ep sym0 | `94.00\,$\pm$\,0.18` |
| T2 16ep gap sym40 | `8.44\,$\pm$\,0.18` |
| T2 16ep gap asym40 | `12.81\,$\pm$\,0.33` |
| T2 16ep mu sym40 | `17.60\,$\pm$\,0.63` |
| T2 16ep mu asym40 | `67.40\,$\pm$\,1.54` |
| T2 16ep süre sym40 | `49.3` |
| T2 32ep sym0 | `94.35\,$\pm$\,0.13` |
| T2 32ep gap sym40 | `14.71\,$\pm$\,0.27` |
| T2 32ep gap asym40 | `16.60\,$\pm$\,0.35` |
| T2 32ep mu sym40 | `47.96\,$\pm$\,0.62` |
| T2 32ep mu asym40 | `95.55\,$\pm$\,0.44` |
| T2 32ep süre sym40 | `97.6` |
| Metin E01 32ep Δgap sym40/asym40 | `sym40'ta 8.58, asym40'ta 9.01 puan genişler` |
| Metin E01 tepe epoch 16 | `16 epoch'ta 12--13` |
| Metin E01 tepe epoch 32 | `32 epoch'ta 21--24` |
| Metin E01 tepe değer | `84.02 ve 81.86` |
| Metin 8ep son TTA'sız sym40 | `(85.70)` |
| Metin ezber aralığı sym | `\%5.46--6.46` |
| Metin test kaçak asym40 temel | `\%19.32'si` |
| Eşit maliyet 16ep değerler | `sym40'ta 85.56'ya, asym40'ta 81.20'ye` |
| Eşit maliyet fark | `+4.02 [3.73, 4.29] ve +6.67 [5.93, 7.45]` |
| Eşit maliyet sym0 | `($-0.85$, Welch` |
| Maliyet H04 GO | `3.63` |
| Maliyet H04 aralık | `3.45--3.76` |
| Maliyet H02 | `2.00` |
| Maliyet oran | `1.81 katı` |
| Maliyet E16 | `1.95 kat eğitim süresi` |
| Temel tek eğitim süresi | `sym40 koşumlarında ortalama 25.2\,s` |
| T4 sym0 değişen/kalan/atılan/kalanH04 | `0.70/0.70/0.72/0.00` |
| T4 sym0 n_kalan/adım | `44\,676/176` |
| T4 sym20 değişen/kalan/atılan/kalanH04 | `20.71/4.25/21.08/2.16` |
| T4 sym20 P/R | `0.868/0.915` |
| T4 sym20 n_kalan/adım | `35\,514/136` |
| T4 sym40 değişen/kalan/atılan/kalanH04 | `40.57/8.42/40.10/5.74` |
| T4 sym40 P/R | `0.912/0.914` |
| T4 sym40 n_kalan/adım | `26\,954/104` |
| T4 asym20 değişen/kalan/atılan/kalanH04 | `9.31/3.64/10.33/2.21` |
| T4 asym20 P/R | `0.776/0.801` |
| T4 asym20 n_kalan/adım | `40\,350/160` |
| T4 asym40 değişen/kalan/atılan/kalanH04 | `16.55/9.89/18.44/6.30` |
| T4 asym40 P/R | `0.806/0.743` |
| T4 asym40 n_kalan/adım | `36\,704/144` |
| Metin öğretmen gerçek sınıf sym40 | `\%85.41'inde` |
| Metin öğretmen gerçek sınıf asym40 | `\%66.20'sinde` |
| T7 sym0 | `0.70/7.24/313/3257/32.7/20.0` |
| T7 sym20 | `4.25/10.05/808/3624/89.7/82.7` |
| T7 sym40 | `8.42/13.49/1165/3673/93.2/86.4` |
| T7 asym20 | `3.64/9.48/634/3598/77.3/68.5` |
| T7 asym40 | `9.89/16.32/1407/4710/76.0/66.8` |
| Metin D15 sym40 | `4.14 puan örneklem-içi uyumdan, 0.92 puan` |
| Metin D15 asym40 | `4.15 ve 2.29` |
| Metin örtüşme | `sym40'ta \%93.2'sini, asimetrik koşullarda \%76--77'sini` |
| T4 tanı sym40 (tta2) | `0.980/0.766/13.64` |
| T4 tanı asym40 (tta2) | `0.868/0.459/12.10` |
| Metin nitel oranlar | `sym40'ta 13.8, asym40'ta 4.4 katıdır` |
| Metin nitel H04 temiz | `\%9.0 ve \%19.5'i` |
| asym40 kuş | `70.14'ten iki yöntemde de 78.2'ye` |
| asym40 kamyon | `75.62'den 81.76'ya ve 85.78'e` |
| asym40 kaçış ort | `\%13.59'a ve \%11.68'e` |
| asym40 kedi | `74.12'den 80.34'e` |
| asym40 kedi>köpek H02 | `\%17.76'dan \%11.70'e` |
| asym40 H04 kaçaklar | `(\%13.64 ve \%14.28)` |
| T5 H01 ΔGO | `$+$0.02 (0.905)` |
| T5 H01 Δboşluk | `$-$0.22 (0.490)` |
| H01 sym20/sym40 | `sym20'de doğruluk 0.64 puan düşer` |
| H01 asym | `asym20 +0.33, asym40 +0.57` |
| H01 ezber asym40 | `\%33.63'ten \%28.45'e ($-5.18$ puan), asym20'de 3.54 puan; sym40'ta ezber değişmez (+0.22` |
| H01 ECE | `0.210'dan 0.025'e` |
| T5 H03 | `$-$1.30 (0.018)` |
| H03 GA | `([$-2.07$, $-0.53$]` |
| H03 köpek | `71.2 $\to$ 41.4` |
| T5 H05 sym40 | `$-$0.76 (0.001)` |
| T5 H05 sym0 | `$+$0.08 (0.564)` |
| H05 vs temel | `temel reçetenin 1.39 puan üstünde` |
| H05 sym0 bedel | `bedeli $-0.33$ puanda` |
| T5 H05 maliyet | `2.00` |
| T5 erken durdurma en büyük | `$+$0.13\,$\pm$\,0.29` |
| T5 gürültülü-val seçim sym40 | `$-$0.08\,$\pm$\,0.19` |
| F4b H02 son epoch | `88.85'e ulaşır (temel reçete 85.70)` |
| D01 | `($-0.24$ [$-0.51$, $+0.03$])` |
| Gürültülü-val H04 ΔGO | `gürültülü-val ΔGO (+0.29)` |
| Gürültülü-val H04 p | `($p_\mathrm{eş}=0.008$, $p_\mathrm{W}=0.014$)` |
| Büzülme sym40 H04 | `sym40'ta 0.49 kat` |
| H04 asym40 gürültülü-val | `gürültülü val'de $-0.39$` |
| T7 sıra sym0 | `T>H04>H02/T>H04>H02/5/5` |
| T7 sıra sym20 | `H02>H04>T/H02>H04>T/3/5` |
| T7 sıra sym40 | `H02>H04>T/H02>H04>T/4/5` |
| T7 sıra asym20 | `H02>H04>T/H04>H02>T/3/5` |
| T7 sıra asym40 | `H04>H02>T/H02>T>H04/0/5` |
| T7 sıra GO | `H02>H04>T/H02>H04>T/3/5` |
| Özet GO (Faz 4 biçimi) | `doğruluğunu 1.54 puan artırır (beş tohumun beşinde; \%95 güven aralığı [+1.26, +1.82])` |
| 5.3 d_z | `$d_z=6.85$` |
| Duyarlılık metin | `0.914'ten 0.766'ya, asym40'ta 0.743'ten 0.459'a` |
| Eşit maliyet Welch | `Welch $p<0.001$` |
| N01 Tartışma ezber | `ezber 8 epoch'ta \%20.61'de kaldı, 32 epoch'ta \%66.41'e çıktı` |
| N01 Tartışma H02/H04 | `H02 temel reçeteyi 1.41 puan geçti, H04 benzer kazancı (+1.49) 3.49 kat maliyetle` |
| N01 T-ek worst satırı | `20.61 [20.20, 21.02] & 84.40 & \iyi{$+$1.41} [0.91, 1.91] & \iyi{$+$1.49} [1.05, 1.94] (3.` |
| N01 T-ek aggre satırı | `35.38 [34.65, 36.12] & 92.00 & $+$0.02 [$-$0.27, 0.30]` |
| N01 Ek D p | `eşleştirilmiş $p=0.0015$, Welch $p<0.001$; beş tohumun beşinde` |
| N01 Ek D 32-8 | `8 epoch'a göre 8.06 puan düşer` |
| N01 karar H02 worst | `sürdürülmüştür` |
| N01 ezber okuma | `ön-kayıtlı okuma kuralına göre sonuç ara durumdur` |
