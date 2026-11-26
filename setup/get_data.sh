#!/usr/bin/env bash
# Verileri resmî kaynaklardan indirir, SHA-256 ile doğrular ve türetilmiş dosyaları üretir (veri setleri dağıtılmaz).
# Türetilen bölme ve gürültü dosyalarının SHA-256'ları ws/data/data_manifest.json'daki değerlerle karşılaştırılır.
set -euo pipefail; cd "$(dirname "$0")/../ws"; PY=${PY:-python}
mkdir -p data/cifar10 data/cifar10n_ham data/noisy data/splits
[ -f data/cifar10/cifar-10-python.tar.gz ] || curl -fsSL -o data/cifar10/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
echo "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce  data/cifar10/cifar-10-python.tar.gz" | sha256sum -c -
# CIFAR-10N insan etiketleri (Wei vd. 2022; yalnız Ek D pilotu). Dosya pickle'dır: veri_ekle_n01.py onu ÇALIŞTIRMADAN
# kısıtlı bir okuyucuyla açar (yalnız numpy dizi yeniden kurucularına izin verilir).
[ -f data/cifar10n_ham/CIFAR-10_human.pt ] || curl -fsSL -o data/cifar10n_ham/CIFAR-10_human.pt https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt
echo "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310  data/cifar10n_ham/CIFAR-10_human.pt" | sha256sum -c -
cp ../expected/data_manifest.json data/data_manifest.beklenen.json
$PY -I scripts/veri_hazirla.py --ws "$PWD"
$PY -I scripts/veri_ekle_d01.py --ws "$PWD" --yaz
$PY -I scripts/veri_ekle_n01.py "$PWD"
$PY -I ../setup/check_data.py
