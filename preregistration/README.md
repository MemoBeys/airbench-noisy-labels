# Pre-registration records (original, unmodified)

The files in `original/` are the pre-registration records exactly as written during the study (Turkish), copied byte for
byte; `SHA256SUMS` lists their hashes (`sha256sum -c SHA256SUMS` from this directory). Each record fixes, before its runs, the
single change, the expected mechanism, the direction and size band of the effect, and the decision rule; the "Sonuç" (result)
section at the end of each file was filled in after the runs and the part above it was not edited afterwards.

## Index

| ID | Topic | Pre-registration date stated in the record | First run of this record | File last modified (includes the result section) | Independent timestamp |
|---|---|---|---|---|---|
| H01 | LS = 0 ablation: how much of airbench94's noise robustness comes from label smoothing 0.2 | 2026-10-09 | 2026-10-09 00:53:51 | 2026-10-09 02:19:35 +0300 | none (file only) |
| H02 | Two-pass hard self-relabeling with the parent run's in-sample TTA2 argmax | 2026-10-09 | 2026-10-09 00:55:06 | 2026-10-09 02:19:35 +0300 | none (file only) |
| H03 | Forward loss correction with a transition matrix estimated from the noisy data | 2026-10-09 | 2026-10-09 00:56:21 | 2026-10-09 02:19:35 +0300 | none (file only) |
| H04 | cleanlab K = 4 out-of-sample cleaning and retraining | 2026-10-09 | 2026-10-09 02:57:39 | 2026-10-09 04:43:23 +0300 | none (file only) |
| H05 | Soft relabeling with the teacher's TTA2 probability vector | 2026-10-09 | 2026-10-09 03:00:05 | 2026-10-09 04:43:23 +0300 | none (file only) |
| D01 | Pre-registered check of H02's clean-data cost at n = 10 (sym0) | 2026-10-09 | 2026-10-09 03:01:22 | 2026-10-09 04:43:23 +0300 | none (file only) |
| E01 | Epoch sweep 8/16/32: does robustness come from the short schedule? (written after the locked test was opened; validation only) | 2026-10-09 06:54 | 2026-10-09 06:58:15 | 2026-10-09 08:12:52 +0300 | none (file only) |
| N01 | CIFAR-10N pilot: memorization and H02 gain under human label noise (designed after the locked test was opened; validation only) | 2026-11-26 | 2026-11-26 22:23:22 | 2026-11-26 23:18:04 +0300 | git commit `afc872d`, 2026-11-26 22:21:32 +0300 (paper repository), before the first run |

Only N01 has an independent timestamp (a git commit made before its first run). For the other records the stated date, the run
log (`runs/BILDIRIM.log` in the Zenodo archive) and the run directories' timestamps are the available evidence; the file
modification time reflects the later addition of the result section. The locked test set was opened once, on 2026-10-09 05:08
(+0300); E01 and N01 were written after that and use the validation split only.

## Glossary of internal terms used in the records

| Term in the records | Term in the paper (TR) | English |
|---|---|---|
| kart, hipotez kartı, ölçüm kartı | ön-kayıt belgesi / ön-kayıt | pre-registration record |
| TUT | sürdürüldü | retained (variant becomes the parent of the next round) |
| ÖLDÜR | bırakıldı | dropped |
| İNCELE | incelemeye alındı | flagged for inspection |
| KAPAT, kapatıldı | kapatıldı | closed |
| 0. geçit, geçit | yararsızlık denetimi | futility check |
| kapı, beklenti kapısı, aşama kapısı | beklenti denetimi | expectation check (pre-registered sanity bands per run stage) |
| tur (tur 1, tur 2), tur kuyruğu | tur | round (of hypotheses), round queue |
| kuyruk | kuyruk | run queue |
| duman, ön-uçuş, tam (aşama 1/2/3) | duman, ön-uçuş, tam | smoke run, pre-flight run, full run (stages 1/2/3) |
| ebeveyn | taban / ebeveyn koşum | parent run (the baseline a variant is compared with) |
| rakip, rakip betik | resmî betik | official (unmodified) airbench script |
| yorum kovası, kova K1…K3, K-DESTEK | ön-kayıtlı yorum kuralı | pre-registered interpretation bucket; K-DESTEK = "supports the hypothesis" |
| kanıt defteri | kanıt defteri | evidence ledger (every number linked to its run files) |
| val5k, train45k, test10k | aynı | 5k validation, 45k training, 10k test split |
| GO | GO | mean accuracy over the four noisy conditions (sym20, sym40, asym20, asym40) |
| K4a, Faz …, şef, deney-tahlilci, hipotez-tasarimcisi, deney-gelistirici, … | — | labels of the research workflow and of the LLM-based tool roles used in it (see the AI-use statement in the paper) |
