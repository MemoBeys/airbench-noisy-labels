#!/usr/bin/env bash
# Koşum çıktılarından (Zenodo arşivi ws/runs + ws/sonuclar) makaledeki bütün sayıları, tabloları ve şekil verilerini yeniden
# üretir; GPU gerekmez. Önce: setup/get_airbench.sh, setup/get_data.sh ve arşivin ws/ altına açılması.
set -euo pipefail; cd "$(dirname "$0")"; PY=${PY:-python}; export DENEY_WS="$PWD/ws"
PA=paper_analysis
mkdir -p $PA/figures/data/nitel $PA/figures/tiles/nitel $PA/evidence/tables
$PY ws/scripts/nitel_panel.py --ws ws --veri-dir $PA/figures/data/nitel --karo-dir $PA/figures/tiles/nitel
$PY $PA/evidence/scripts/build_evidence.py
$PY $PA/evidence/scripts/build_tables.py
$PY -I $PA/analiz/stats_audit.py
$PY $PA/analiz/ek_tamamlayici.py
(cd $PA/figures/scripts && for f in f1_isi_haritasi f2_go_nokta f3_asym40_sinif f4_maliyet f4b_egri f5_epoch_tarama f6_nitel_panel; do $PY $f.py; done)
$PY $PA/analiz/hero_veri.py
(cd $PA/figures/scripts && ${PYFIG:-$PY} f0_hero.py tr && ${PYFIG:-$PY} f0_hero.py en)  # matplotlib gerekir
$PY $PA/analiz/n01_tahlil.py
$PY verify.py
