#!/usr/bin/env bash
# Step 4: validation check on held-out training identities (retrains without them, then scores the validation lists).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
python -m fvmatch.validate
