#!/usr/bin/env bash
# Resmî airbench deposunu sabit commit'e çeker (kod bu depoda dağıtılmaz) ve betiğin SHA-256'sını doğrular.
set -euo pipefail; cd "$(dirname "$0")/../ws"
COMMIT=4c1b6d1e3889b037efadcfd5c0ea65b246592362
[ -d rakip/airbench ] || git clone https://github.com/KellerJordan/cifar10-airbench.git rakip/airbench
git -C rakip/airbench checkout -q $COMMIT
echo "704e29251a5207d8aed8a35adf13f772ff386b90a712aaddc2a28854385b536e  rakip/airbench/airbench94_muon.py" | sha256sum -c -
