#!/usr/bin/env bash
# Step 3: train the selected model on all training identities and write the checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
python -m fvmatch.train --out "${1:-$FVM_DATA/work/train/model.pt}"
python -m fvmatch.system stats --ckpt "${1:-$FVM_DATA/work/train/model.pt}"
