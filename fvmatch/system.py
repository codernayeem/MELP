"""The frozen system: one checkpoint file holds the tower weights, the configuration and the scoring statistics
(the voice-to-face age map, fitted on training identities). Scoring a list needs only this file and the encoder
features of the list's files (fvmatch.extract); the training data is not needed.

    python -m fvmatch.system stats --ckpt checkpoints/model.pt     # print the stored configuration and statistics
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fvmatch import data as D
from fvmatch import paths
from fvmatch import score as SC
from fvmatch.model import Model, empty_model

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT = paths.CHECKPOINTS / "model.pt"


def save(model: Model, cfg: dict, out, held_out: bool = False) -> Path:
    """Weights + config + scoring statistics. The age map always leaves the validation identities out."""
    from fvmatch.split import validation_ids

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ck = {
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": cfg,
        "face_dims": [D.cache_dim(e) for e in cfg["face"]],
        "voice_dims": [D.cache_dim(e) for e in cfg["voice"]],
        "age_map": list(SC.age_calibration(set(validation_ids()))),
        "validation_ids_held_out": bool(held_out),
    }
    torch.save(ck, out)
    return out


def load(path=DEFAULT) -> tuple[Model, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = empty_model(ck["config"], ck["face_dims"], ck["voice_dims"])
    model.load_state_dict(ck["state"])
    return model.to(DEV).eval(), ck


@torch.no_grad()
def project(tower, x: np.ndarray, batch: int = 65536) -> np.ndarray:
    out = [tower(torch.as_tensor(np.asarray(x[i: i + batch]), device=DEV).float()).cpu().numpy()
           for i in range(0, len(x), batch)]
    return np.concatenate(out) if out else np.zeros((0, tower.out_dim), np.float32)


def score(pairs: pd.DataFrame, source: str, path=DEFAULT) -> np.ndarray:
    """pairs: face_sha1, voice_sha1, track; files embedded as feature source `source`. Similarity per row."""
    model, ck = load(path)
    cfg = ck["config"]
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    fz = project(model.face, D.features(source, cfg["face"], fu).astype(np.float32))
    vz = project(model.voice, D.features(source, cfg["voice"], vu).astype(np.float32))
    f = fz[pd.Index(fu).get_indexer(pairs.face_sha1)]
    v = vz[pd.Index(vu).get_indexer(pairs.voice_sha1)]
    n = len(pairs)
    src = np.array([source] * n)
    return SC.score_pairs(cfg["score"], tuple(ck["age_map"]), f, v, pairs.track.to_numpy(), src,
                          pairs.face_sha1.to_numpy(), src, pairs.voice_sha1.to_numpy())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats"])
    ap.add_argument("--ckpt", default=str(DEFAULT))
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    n = sum(v.numel() for k, v in ck["state"].items() if k.endswith(("weight", "bias")))
    print(f"{a.ckpt}: sha256 {sha256(Path(a.ckpt))}")
    print(f"face encoders {ck['config']['face']} dims {ck['face_dims']}")
    print(f"voice encoders {ck['config']['voice']} dims {ck['voice_dims']}")
    print(f"trainable parameters {n}; age map a0={ck['age_map'][0]:.4f} b={ck['age_map'][1]:.4f}; "
          f"validation identities held out: {ck['validation_ids_held_out']}")


if __name__ == "__main__":
    main()
