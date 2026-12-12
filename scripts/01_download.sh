#!/usr/bin/env bash
# Step 1: training data. FLAG 2027 challenge data: place it by hand under $FVM_DATA/raw/challenge/
# (train_set/, the organisers' meta_file_train_set.csv). VoxBlink2 annotations (vb2_meta.tar.gz, asr_res.tar.gz,
# https://voxblink2.github.io/) go to $FVM_DATA/raw/youtube/_meta/.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
python -m fvmatch.download.archives                       # MAV-Celeb v1/v2/v3, VoxCeleb2 dev/test, VoxCeleb1 test
python -m fvmatch.download.youtube vox1test --workers 2   # VoxCeleb1 test faces (official face tracks)
python -m fvmatch.download.youtube vox1test --finalize
python -m fvmatch.download.youtube voxblink2 --build-candidates
python -m fvmatch.download.youtube voxblink2 --workers 2 --segments resources/voxblink2_rows.parquet
python -m fvmatch.download.youtube voxblink2 --finalize
