# When Fast Training Meets Noisy Labels — airbench94 under label noise

Code, pre-registration records and reproduction scripts for

> Mehmet YIGIT and Ilker YONCACI. **When Fast Training Meets Noisy Labels: Short Budgets, Memorization and the Cost of
> Self-Relabeling in airbench94.** Manuscript, 2026 (not yet published).
> Turkish version: *Hızlı Eğitim Gürültülü Etiketle Buluşunca: airbench94'te Kısa Bütçe, Ezber ve Öz-Yeniden
> Etiketlemenin Maliyeti*.

Recorded run outputs (every run of the paper): Zenodo, DOI `<ZENODO_DOI>`.
Repository: https://github.com/MemoBeys/airbench-noisy-labels

<p align="center">
  <img src="docs/figures/fig1_overview.png" width="100%"
       alt="Left: the three steps of hard self-relabeling (train on noisy labels, relabel with the teacher's in-sample argmax, retrain) and one example image for each teacher decision. Right: val5k accuracy at equal compute for the baseline recipe, H02, H04 and a 16-epoch run.">
</p>

**Figure 1.** The three steps of hard self-relabeling (H02), one randomly drawn example for each of three teacher decisions (corrected, missed, corrupted) on sym40 (rates are five-seed means), and accuracy at equal compute. The right panel shows val5k accuracy (mean of sym40 and asym40, n=5; the 16-epoch run is post-test and exploratory); locked test results are in Table 3. Example images: CIFAR-10 training set.

## Summary

airbench94 reaches 94% test accuracy on CIFAR-10 in a few seconds on one GPU and is tuned on clean labels. This study
measures the unmodified `airbench94_muon` recipe under symmetric and asymmetric synthetic label noise (sym20, sym40,
asym20, asym40, plus clean sym0) and builds two cleaning steps on top of it, both run with five seeds under hypotheses and
decision rules written before the runs:

- **H02, hard self-relabeling.** Train the recipe once on the noisy labels, replace every training label with the model's
  own in-sample argmax prediction, and train the recipe again from scratch on these labels (2× training compute).
- **H04, out-of-sample confident learning.** Flag label errors with cleanlab 2.9.0 on K = 4 fold out-of-sample
  probabilities, remove the flagged examples and retrain (3.63× training compute).

Methods were selected on a clean validation split (val5k, held out from the 50k training set); the test set (test10k) was
opened once, after that decision. Analyses run after the test opening are marked exploratory. The paper claims neither
methodological novelty nor a new accuracy level on CIFAR-10: relabeling with a model's own predictions is a known idea,
and the contribution is its measurement and cost in the seconds-scale regime.

## Main results

- **The short budget memorizes little.** At the default 8 epochs under 40% symmetric noise, the prediction without TTA
  matches the noisy label for only 5.46% of the noisy-labeled training examples. In a validation-only epoch sweep run
  after the test opening, this rate rises to 47.96% at 32 epochs, and the noise gap widens (Table 2, Figure 3). The
  sweep does not separate the number of epochs from the longer low-learning-rate phase.
- **H02 (locked test):** the mean over the four noisy conditions (GO) rises from 89.20% to 90.73%, +1.54 pp at 2× compute,
  in five of five seeds (95% CI [+1.26, +1.82]) (Table 3).
- **H04 (locked test):** +1.30 pp GO at 3.63× compute, with no significant loss on clean data (Table 3).
- **Limit: H02 has a cost on clean data.** With clean labels (sym0), H02 is 0.33 pp below the baseline recipe on the
  locked test, a significant loss; H04 avoids it (−0.11 pp, not significant) but costs 3.63× instead of 2× compute.
- **Limit: the equal-compute comparison is exploratory.** It was not pre-registered and was computed after the test
  opening, on val5k only: spending the extra compute on 16-epoch training instead of a second training run gave lower
  accuracy in the noisy conditions and higher accuracy on clean data (Figure 1, right).
- **CIFAR-10N pilot (pre-registered, designed after the test opening, validation only):** with the worst human labels,
  memorization at 8 epochs stays at 20.61%; H02 is 1.41 pp above the baseline recipe and H04 gives a similar gain
  (+1.49 pp) at 3.49× compute (ESM Table D1). There is no locked-test result for human label noise.
- **Scope:** one dataset, architecture and recipe (CIFAR-10, `airbench94_muon`, eight epochs) and class-balanced
  synthetic noise; see "Limitations" below.

**Table 3.** Clean accuracy [%] (mean ± std, n=5 seeds) and difference Δ [pp] relative to the baseline recipe. <b>Bold</b>/<i>italic</i> = significantly better/worse; plain = not significant.

| Condition | Baseline recipe<br>Acc. [%] | H02 (hard self-relabeling)<br>Acc. [%] | H02<br>Δ | H02<br>p | H04 (cleaning with OOS CL)<br>Acc. [%] | H04<br>Δ | H04<br>p |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| *Val5k (clean labels; method selection was performed on this set)* | | | | | | | |
| sym0 | 93.56 ± 0.23 | 93.15 ± 0.26 | −0.41 | 0.104 | 93.28 ± 0.26 | −0.28 | 0.259 |
| sym20 | 91.06 ± 0.31 | **91.79 ± 0.09** | **+0.72** | 0.028 | 91.57 ± 0.15 | +0.51 | 0.107 |
| sym40 | 87.43 ± 0.12 | **89.58 ± 0.11** | **+2.15** | &lt;0.001 | **89.29 ± 0.19** | **+1.86** | &lt;0.001 |
| asym20 | 91.39 ± 0.35 | 91.93 ± 0.31 | +0.54 | 0.104 | 91.81 ± 0.22 | +0.42 | 0.152 |
| asym40 | 85.97 ± 0.80 | **87.87 ± 0.65** | **+1.90** | 0.015 | **88.05 ± 0.37** | **+2.08** | 0.017 |
| GO | 88.96 ± 0.26 | **90.29 ± 0.23** | **+1.33** | &lt;0.001 | **90.18 ± 0.08** | **+1.22** | &lt;0.001 |
| *Test10k (locked; evaluated once)* | | | | | | | |
| sym0 | 93.75 ± 0.16 | *93.42 ± 0.11* | *−0.33* | 0.007 | 93.64 ± 0.16 | −0.11 | 0.318 |
| sym20 | 91.18 ± 0.29 | **92.28 ± 0.04** | **+1.10** | 0.004 | **91.87 ± 0.12** | **+0.69** | 0.026 |
| sym40 | 88.10 ± 0.20 | **90.17 ± 0.16** | **+2.07** | &lt;0.001 | **89.55 ± 0.17** | **+1.44** | 0.002 |
| asym20 | 91.72 ± 0.13 | **92.27 ± 0.05** | **+0.55** | 0.004 | **92.15 ± 0.12** | **+0.44** | 0.014 |
| asym40 | 85.78 ± 0.36 | **88.21 ± 0.44** | **+2.43** | 0.001 | **88.41 ± 0.53** | **+2.63** | 0.003 |
| GO | 89.20 ± 0.14 | **90.73 ± 0.15** | **+1.54** | &lt;0.001 | **90.49 ± 0.16** | **+1.30** | &lt;0.001 |

<sub>p: the larger of the paired t and Welch t values; Holm-5 corrected (the five conditions of the hypothesis) in condition rows, uncorrected for GO (primary endpoint). Significant = both tests p&lt;0.05 (the retain decision also requires this); values of &lt;0.001 rely on the normality assumption of the t tests (Section 4). Δ is computed from unrounded means. sym0 = clean data. GO: per-seed mean of sym20, sym40, asym20 and asym40. Val and test models are independent training runs.</sub>

## Figures

**Figure 2.** Clean val5k accuracy during training (no TTA, end of epoch), mean ± std (n=5): baseline recipe (dark gray) and the second training run of H02 (student, blue). 8 epochs, 176 steps.

<p align="center"><img src="docs/figures/fig2_training_curve.png" width="70%" alt="Clean val5k accuracy per epoch for the baseline recipe and the H02 student"></p>

**Figure 3.** Post-test epoch sweep of the baseline recipe (val5k/train45k only; 8 epochs = default): (a) clean-validation accuracy, (b) memorization μ (rate of no-TTA predictions matching the noisy label). Small markers are single seeds; large marker and bar are mean ± std (n=5).

<p align="center"><img src="docs/figures/fig3_epoch_sweep.png" width="85%" alt="Epoch sweep 8/16/32: clean validation accuracy and memorization"></p>

**Figure 4.** Noise condition × method map, difference Δ vs. the baseline recipe [pp]: (a) test10k (accuracy [%] on top), (b) val5k, all hypotheses (H01–H05; H01 condition cells exploratory). Color and <sup>*</sup> only in cells significant in both tests (condition cells Holm-corrected, GO uncorrected): blue increase, red decrease; gray not measured.

<p align="center"><img src="docs/figures/fig4_condition_method_map.png" width="75%" alt="Noise condition by method map of accuracy differences on test10k and val5k"></p>

**Figure 5.** GO accuracy on val5k (open circle) and test10k (filled square) (per-seed mean over the four noisy conditions); colors denote method identity (dark gray: baseline recipe). Small markers are single seeds (n=5); large marker and bar are mean ± 95% CI.

<p align="center"><img src="docs/figures/fig5_go_accuracy.png" width="60%" alt="GO accuracy per method on val5k and test10k with single seeds and 95% CI"></p>

**Figure 6.** Per-class breakdown on asym40 test10k, mean ± std (n=5): (a) class accuracy (on the left, the source classes whose labels are flipped in the Patrini mapping), (b) rate at which source-class examples are predicted as the flip target (lower is better). Shading: cat↔dog swap pair.

<p align="center"><img src="docs/figures/fig6_asym40_per_class.png" width="85%" alt="Per-class accuracy and leakage into the flip target on asym40"></p>

**Figure 7.** Cost–accuracy: the horizontal axis is the ratio of algorithmic training time to the baseline recipe over the four noisy conditions (H04 bar: range across conditions), the vertical axis is GO accuracy, mean ± 95% CI (n=5). Dashed line: baseline recipe–H02.

<p align="center"><img src="docs/figures/fig7_cost_accuracy.png" width="60%" alt="Relative training cost versus GO accuracy"></p>

Figures are rendered from the manuscript's pgfplots/TikZ sources; their data files are regenerated and checked by the
quick start below (`expected/fig_*.dat`).

## Tables

Table 3 is shown above. All numbers below are those of the manuscript; `verify.py` regenerates and checks them.
In coloured columns, **bold** = significantly better and *italic* = significantly worse (blue/red in the paper).

<details>
<summary><b>Table 1.</b> airbench94 replication: official 50k→test10k protocol, accuracy with TTA2 and without TTA. Literature rows were not produced under the same conditions; no color coding is applied.</summary>

| Source | Hardware | n | TTA2 [%] | No TTA [%] |
|:---|:---:|:---:|:---:|:---:|
| airbench94_muon (README)<sup>a</sup> | A100 | 200 | 94.01 | – |
| airbench94 (original paper's 4th table)<sup>a</sup> | A100 | 10 000 | 94.01 ± 0.128 | 93.25 |
| This work: airbench94_muon, unmodified | RTX 3050 | 5 | 93.92 ± 0.14 | 93.11 ± 0.17 |
| Internal anchor, sym0: 45k→val5k<sup>b</sup> | RTX 3050 | 5 | 93.56 ± 0.23 | – |
| Internal anchor, sym0: 45k→test10k<sup>b</sup> | RTX 3050 | 5 | 93.75 ± 0.16 | – |

<sub><sup>a</sup>Taken from the literature. No std is reported for airbench94_muon; the ±0.128 proxy belongs to the TTA configuration of the same architecture (original paper's 4th table, n=10 000). The replication tolerance is ±0.26 points (2×proxy std). <sup>b</sup>Clean reference for the noise experiments; the protocol differs (45k training, 176 steps). Our hardware: RTX 3050 Laptop 4 GB.</sub>

</details>

<details>
<summary><b>Table 2.</b> Epoch sweep of the baseline recipe (val5k/train45k, n=5; test not used). 8 epochs is the reference; <b>bold</b>/<i>italic</i> = significantly better/worse than the reference.</summary>

| Epochs | Steps | Clean val<br>sym0 [%] | Noise gap [pp]<sup>a</sup><br>sym40 ± SE | Noise gap [pp]<sup>a</sup><br>asym40 ± SE | Memorization μ [%]<sup>b</sup><br>sym40 | Memorization μ [%]<sup>b</sup><br>asym40 | Training<br>[s] |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 8 | 176 | 93.56 ± 0.23 | 6.13 ± 0.11 | 7.59 ± 0.37 | 5.46 ± 0.13 | 33.63 ± 1.02 | 25.2 |
| 16 | 352 | **94.00 ± 0.18** | *8.44 ± 0.18* | *12.81 ± 0.33* | *17.60 ± 0.63* | *67.40 ± 1.54* | *49.3* |
| 32 | 704 | **94.35 ± 0.13** | *14.71 ± 0.27* | *16.60 ± 0.35* | *47.96 ± 0.62* | *95.55 ± 0.44* | *97.6* |

<sub>Mechanism measurement on the validation/training sets only, performed after the test set had been opened; not an input to method selection. Columns other than the gap are mean ± std. Seeds are not paired; no correction is applied. <sup>a</sup>sym0 − condition clean validation accuracy, in percentage points (pp); ± is the Welch standard error (SE) of the difference between two independent cells; significance: the bootstrap 95% CI of the change relative to 8 epochs excludes 0. <sup>b</sup>Fraction of noisy-labeled training examples whose prediction without TTA matches the noisy label. Significance in the other columns: Welch t, p&lt;0.05. Training time for sym40 runs, RTX 3050 Laptop.</sub>

</details>

<details>
<summary><b>Table 4.</b> Accounting of the final training set (train45k, val runs, mean over 5 seeds; rates [%]). Color: residual noise <b>lower</b>/<i>higher</i> than the input noise (in 5/5 seeds); diagnostic rows uncoloured.</summary>

| Condition | Input<br>noise | H02<br>changed | H02<br>residual | H04<br>removed | H04<br>P | H04<br>R | H04<br>residual | H04<br>n<sub>kept</sub> | H04<br>steps |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| sym0 | 0.00 | 0.70 | *0.70* | 0.72 | – | – | 0.00 | 44 676 | 176 |
| sym20 | 20.00 | 20.71 | **4.25** | 21.08 | 0.868 | 0.915 | **2.16** | 35 514 | 136 |
| sym40 | 40.00 | 40.57 | **8.42** | 40.10 | 0.912 | 0.914 | **5.74** | 26 954 | 104 |
| asym20 | 10.00 | 9.31 | **3.64** | 10.33 | 0.776 | 0.801 | **2.21** | 40 350 | 160 |
| asym40 | 20.00 | 16.55 | **9.89** | 18.44 | 0.806 | 0.743 | **6.30** | 36 704 | 144 |
| *Detector diagnostic: same filter, in-sample TTA2 probabilities (no training, uncoloured)<sup>a</sup>* | | | | | | | | | |
| sym40 | 40.00 | – | – | – | 0.980 | 0.766 | 13.64 | – | – |
| asym40 | 20.00 | – | – | – | 0.868 | 0.459 | 12.10 | – | – |

<sub>Changed: fraction of examples whose label H02 changed; residual: fraction of labels in the final training set that differ from the true label; P/R: precision/recall of the cleanlab flags against the true noise (undefined for sym0). The baseline recipe trains for 176 steps. Clean labels are read only by the evaluator. <sup>a</sup>The trained counterpart was not run; for comparison with the OOS rows.</sub>

</details>

<details>
<summary><b>Table 5.</b> Ablation: accuracy difference Δ [pp] relative to the parent and cost (multiple of one baseline-recipe training run). <b>Bold</b>/<i>italic</i> = significantly better/worse.</summary>

| Change | Parent | ΔGO<br>Val | ΔGO<br>Test | Δsym0<br>Val | Δsym0<br>Test | Cost [×] |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| + hard self-relabeling: one relabeling step, two training runs (H02) | baseline | **+1.33** | **+1.54** | −0.41 | *−0.33* | 2.00 |
| + flag-and-remove with K=4 OOS CL, then retrain (H04) | baseline | **+1.22** | **+1.30** | −0.28 | −0.11 | 3.63 |
| Relabel → remove and in-sample → OOS detector (H04)<sup>a</sup> | H02 | −0.11 | *−0.24* | +0.13 | +0.22 | 3.63 |
| H02, clean-data cost, n=10 seeds (D01)<sup>b</sup> | baseline | – | – | −0.24 | – | 2.00 |

<sub>Significant = paired and Welch t both p&lt;0.05; ΔGO uncorrected (primary endpoint), Δsym0 Holm-5 (the five conditions of the hypothesis), D01 a single measurement, uncorrected. Cost: ratio of algorithmic training time to that of the baseline recipe over the 4 noisy conditions (mean). <sup>a</sup>The two differences change together; no single-variable separation was performed. <sup>b</sup>Seeds 0–9; other rows seeds 0–4.</sub>

</details>

<details>
<summary><b>Table 6.</b> Teacher quality (in-sample and OOS argmax), H02–H04 flag overlap and selection with noisy val (exploratory, not pre-registered; train45k/val5k, n=5). Color: significantly <b>better</b>/<i>worse</i> than in-sample.</summary>

| Condition | Residual [%]<sup>a</sup><br>ρ<sub>in</sub> | Residual [%]<sup>a</sup><br>ρ<sub>OOS</sub> | Corrupted<sup>b</sup><br>in | Corrupted<sup>b</sup><br>OOS | Overlap [%]<sup>c</sup><br>∩/H04 | Overlap [%]<sup>c</sup><br>Jaccard | Ranking by val5k<sup>d</sup><br>clean | Ranking by val5k<sup>d</sup><br>noisy | Ranking by val5k<sup>d</sup><br>seeds |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| sym0 | 0.70 | *7.24* | 313 | *3 257* | 32.7 | 20.0 | B&gt;H04&gt;H02 | B&gt;H04&gt;H02 | 5/5 |
| sym20 | 4.25 | *10.05* | 808 | *3 624* | 89.7 | 82.7 | H02&gt;H04&gt;B | H02&gt;H04&gt;B | 3/5 |
| sym40 | 8.42 | *13.49* | 1 165 | *3 673* | 93.2 | 86.4 | H02&gt;H04&gt;B | H02&gt;H04&gt;B | 4/5 |
| asym20 | 3.64 | *9.48* | 634 | *3 598* | 77.3 | 68.5 | H02&gt;H04&gt;B | H04&gt;H02&gt;B | 3/5 |
| asym40 | 9.89 | *16.32* | 1 407 | *4 710* | 76.0 | 66.8 | H04&gt;H02&gt;B | H02&gt;B&gt;H04 | 0/5 |
| GO | – | – | – | – | – | – | H02&gt;H04&gt;B | H02&gt;H04&gt;B | 3/5 |

<sub>Measurement only: no training was run on the set relabeled by OOS argmax; OOS predictions come from the K=4 fold teachers of H04 (33 750 examples, 128 steps), in-sample predictions from the teacher of H02 (45 000 examples, 176 steps). Significant = paired and Welch t both p&lt;0.05 (Holm-5, five conditions). <sup>a</sup>Residual noise ρ: fraction of training examples whose argmax label differs from the true label (ρ<sub>in</sub> = training set of H02). <sup>b</sup>Number of examples whose correct label is changed to an incorrect one (in: in-sample). <sup>c</sup>∩/H04: share of the H04 flags that H02 also changes; Jaccard: intersection-over-union ratio of the two sets. <sup>d</sup>Ranking from highest to lowest by mean clean/noisy val5k accuracy (B: baseline recipe); seeds: number of seeds for which the full ranking of the three methods is identical on the two val sets.</sub>

</details>

<details>
<summary><b>Table 7.</b> Failed attempts and the eliminated strategy (val5k, n=5). Colour: significantly <b>better</b>/<i>worse</i> than the reference; cost as a multiple of baseline-recipe training.</summary>

| Attempt | Single change | Metric (val) | Value (p) | Cost [×] | Decision |
|:---|:---:|:---:|:---:|:---:|:---:|
| H01 | LS 0.2 → 0 | ΔGO | +0.02 (0.905) | 1.00 | dropped |
|  |  | Δgap<sup>a</sup> | −0.22 (0.490) |  |  |
| H03 | + forward loss correction, T̂ from noisy data | Δasym40 | *−1.30 (0.018)* | 1.00 | dropped |
|  |  | dog accuracy [%], asym40 | 71.2 → 41.4<br>(bimodal)<sup>b</sup> |  |  |
| H05 | hard → soft target in H02 | Δsym40 (vs. H02) | *−0.76 (0.001)* | 2.00 | closed<sup>c</sup> |
|  |  | Δsym0 (vs. H02) | +0.08 (0.564) |  |  |
| Early stopping | oracle: clean-validation peak epoch | largest headroom [pp], asym40 | +0.13 ± 0.29 | – | eliminated<sup>d</sup> |
|  | selection on noisy validation | selected − last [pp], sym40 | −0.08 ± 0.19 |  |  |

<sub>p: the larger of the paired and Welch t tests; significant = both p&lt;0.05. H05 rows are Holm-2 corrected (the two conditions of the hypothesis); H01 ΔGO (primary endpoint), Δgap and the single-condition H03 are uncorrected. <sup>a</sup>Change in the (sym0−GO) gap relative to the baseline recipe (same rule as Table 2; the pre-registration defines the same metric with the opposite sign); pre-registered kill criterion. <sup>b</sup>Per-seed values 17.0, 95.4, 94.6, 0.0, 0.0; cat↔dog swap. <sup>c</sup>Closed on futility grounds; GO not measured. <sup>d</sup>No pre-registration was written; headroom is 0.00 in the other conditions.</sub>

</details>

## What is (not) in this repository

The official airbench script is **not** redistributed: `setup/get_airbench.sh` fetches commit `4c1b6d1` and checks its SHA-256;
it is run unmodified through `ws/scripts/rakip_kos.py`. CIFAR-10 and CIFAR-10N are **not** redistributed: `setup/get_data.sh`
downloads them from the official sources and checks SHA-256 values; all derived split/noise files are regenerated and compared
with `expected/data_manifest.json`.

## Layout
- `ws/` — experiment side: data preparation and synthetic noise (`scripts/gurultu.py`, `veri_hazirla.py`, `veri_ekle_d01.py`,
  `veri_ekle_n01.py`), the bridge around the unmodified airbench script (`scripts/rakip_kos.py`), the method variants
  (`varyantlar/h01-ls0` … `h05-softrelabel`, `e01-epoch`, `_k5test` for the locked-test runs) and run-level analyses.
- `run/` — `run_one.py` (one run → `ws/runs/<time>_<variant>_s<seed>/`), `run_queue.sh`, and `queues/paper_runs.tsv`
  (every run reported in the paper, in its original order, with its parent run).
- `paper_analysis/` — recomputes every number, table and figure data file from the run outputs (`analiz/stats_audit.py`,
  `evidence/scripts/`, `figures/scripts/`, `analiz/hero_veri.py`, `analiz/n01_tahlil.py`).
- `expected/` — the values printed in the paper (claims, table environments, figure data) used by `verify.py`.
- `preregistration/` — the pre-registration records, byte-identical, with `SHA256SUMS`, an English index and a glossary.
- `docs/figures/` — the figures shown in this README.

## Quick start (analysis only, no GPU)
```bash
python3.10 -m venv .venv && . .venv/bin/activate && pip install -r environment/requirements.txt
bash setup/get_airbench.sh && bash setup/get_data.sh
# download the Zenodo archive (<ZENODO_DOI>) and extract it into ws/  (creates ws/runs and ws/sonuclar)
PY=python bash reproduce_analysis.sh          # ends with verify.py: "DOĞRULAMA HATA: 0"
```

## Re-running the experiments (GPU)
`bash run/run_queue.sh` re-runs all runs (≈7 GPU-hours on an RTX 3050 Laptop 4 GB; `torch.compile` default mode with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, batch size unchanged). `cudnn.benchmark` (set by the official script)
makes runs non-bit-reproducible; numbers should agree within seed variance, not bit-for-bit. See `REPRODUCE.md` for the
mapping from each table/figure to commands and expected values.

## Pre-registration

Each record in `preregistration/original/` fixes, before its runs, the single change, the expected mechanism, the
direction and size band of the effect and the decision rule; the result section was added after the runs. The locked test
set was opened once. E01 (epoch sweep) and N01 (CIFAR-10N pilot) were written after the test opening and use the
validation split only. `preregistration/README.md` gives an English index (dates, first runs, timestamps) and a glossary
of the Turkish internal terms.

## Limitations (from the paper)

- One dataset, architecture and recipe (CIFAR-10, `airbench94_muon`, eight epochs) and class-balanced synthetic noise;
  for human-annotated noise only a pre-registered pilot on val5k was run (CIFAR-10N, ESM Appendix D).
- Robust losses of the same cost, weight averaging, consensus retraining and a two-model ensemble were not run, so the gain
  of H02 is positioned only relative to longer training and H04; for H04 the shares of data loss and step loss are not
  separated.
- Methods were selected on the clean-label val5k; with a noisy validation set (exploratory) the GO ranking is preserved,
  but the ranking in the asymmetric conditions changes and the pre-registered decision for H04 becomes sensitive to
  the choice of threshold.
- Five seeds per cell; GPU nondeterminism makes the seed pairing nominal, so small differences should be read with
  caution. Cost is reported only in relative terms (single laptop GPU).

## License

Code: MIT (see `LICENSE`). Zenodo archive of run outputs: CC BY 4.0. CIFAR-10, CIFAR-10N and the official airbench code
are not included; they are downloaded from their sources under their own terms.

## Citation

```bibtex
@unpublished{yigit2026fastnoisy,
  title  = {When Fast Training Meets Noisy Labels: Short Budgets, Memorization and the Cost of
            Self-Relabeling in airbench94},
  author = {YIGIT, Mehmet and YONCACI, Ilker},
  note   = {Manuscript},
  year   = {2026}
}
```

See also `CITATION.cff`. Comments in the code are partly in Turkish.

## Contact

For questions, please open an issue on the GitHub repository.
