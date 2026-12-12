"""Filesystem layout.

Everything that is downloaded or computed lives below one data root (environment variable FVM_DATA, default
<repo>/data):

    raw/challenge/            FLAG 2027 challenge data as distributed (train_set/, dev_set/, eval lists, gender csv)
    raw/mavceleb/             MAV-Celeb v1 / v2 / v3 zips
    raw/vox2/                 VoxCeleb2 mp4 zips
    raw/vox1/                 VoxCeleb1 test wav and txt zips
    raw/youtube/<dataset>/    VoxCeleb1 test faces and VoxBlink2 segments fetched from YouTube
    features/<source>/<encoder>/{index.parquet, emb.npy, meta.json[, windows.*]}
    features/<source>/items_face.parquet, items_voice.parquet, dropped.parquet, errors.parquet
    work/                     list registry, cached tables, run outputs
    models/                   pretrained weights that are not on the Hugging Face hub
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "system.yaml"
CHECKPOINTS = REPO / "checkpoints"
RESOURCES = REPO / "resources"


def data_root() -> Path:
    return Path(os.environ.get("FVM_DATA", REPO / "data"))


def raw() -> Path:
    return data_root() / "raw"


def challenge() -> Path:
    return raw() / "challenge"


def features(source: str | None = None) -> Path:
    root = data_root() / "features"
    return root / source if source else root


def work() -> Path:
    d = data_root() / "work"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models() -> Path:
    return data_root() / "models"


def logs() -> Path:
    d = data_root() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_cache() -> str:
    d = os.environ.get("FVM_MODEL_CACHE", os.path.expanduser("~/.cache/fvmatch_models"))
    os.makedirs(d, exist_ok=True)
    return d
