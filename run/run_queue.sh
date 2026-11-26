#!/usr/bin/env bash
# Kuyruktaki koşumları sırayla koşturur (GPU gerekir; tamamı RTX 3050'de ≈7 GPU-saat). Kullanım: bash run/run_queue.sh [desen]
set -euo pipefail; cd "$(dirname "$0")/.."; DESEN=${1:-.}
grep -v '^#' run/queues/paper_runs.tsv | grep -E "$DESEN" | while IFS=$'\t' read -r i v s eb kom; do
  (cd ws && python ../run/run_one.py --varyant "$v" --seed "$s" ${eb:+--ebeveyn "$eb"} -- $kom)
done
