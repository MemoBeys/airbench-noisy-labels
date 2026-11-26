# airbench94 under label noise — reproduction code

Code for the paper *When Fast Training Meets Noisy Labels: Short Budgets, Memorization and the Cost of Self-Relabeling in
airbench94* (Turkish title: *Hızlı Eğitim Gürültülü Etiketle Buluşunca: airbench94'te Kısa Bütçe, Ezber ve Öz-Yeniden
Etiketlemenin Maliyeti*). Code: <GITHUB_URL> · Run outputs (Zenodo): <ZENODO_DOI>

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

Licence: see `LICENSE`. Comments in the code are partly in Turkish.
