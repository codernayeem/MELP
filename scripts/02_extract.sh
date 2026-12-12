#!/usr/bin/env bash
# Step 2: features of every training source (GPU, resumable); then the South Asian identity groups are rebuilt
# from language labels and compared with resources/idsets (the configuration uses the shipped lists).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
for s in challenge mavv1 mavv2 mavv3 vox1test vox2test vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 voxblink2; do
  python -m fvmatch.extract.run "$s" --pass all --workers 12
done
python -m fvmatch.download.idsets --out "$FVM_DATA/work/idsets"   # rebuilds the shipped lists (resources/idsets) from language labels
for f in vox2dev_south_asian.txt voxblink2_south_asian.txt; do cmp <(sort resources/idsets/$f) <(sort "$FVM_DATA/work/idsets/$f") && echo "$f identical to the shipped list"; done
