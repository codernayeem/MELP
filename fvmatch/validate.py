"""Validation on held-out TRAINING identities (fvmatch.split): the system's recipe is trained again with the
validation identities left out, then scored on the validation lists.

    python -m fvmatch.validate                  # train the held-out model (GPU, a few minutes) and report
    python -m fvmatch.validate --ckpt PATH      # report for an existing held-out checkpoint

EER is computed per list (as in the challenge), averaged over the 20 lists of a group. Summary per track: the mean
of (mean over heard groups, mean over unheard groups). Writes work/validation/report.csv.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from fvmatch import data as D
from fvmatch import paths
from fvmatch import score as SC
from fvmatch import split as SP
from fvmatch import system as SY

NAMES = {"flag": "FLAG train", "mav": "MAV-Celeb", "vox": "VoxCeleb2 dev", "vb2": "VoxBlink2"}


def eer(s: np.ndarray, y: np.ndarray) -> float:
    """Equal error rate in %, linear interpolation between the two ROC points around FNR = FPR."""
    o = np.argsort(-s, kind="stable")
    y = y[o]
    P, N = y.sum(), len(y) - y.sum()
    tpr = np.concatenate([[0], np.cumsum(y) / P])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / N])
    fnr = 1 - tpr
    i = np.flatnonzero(fnr <= fpr)[0]
    if i == 0:
        return 0.0
    a0, a1 = fnr[i - 1] - fpr[i - 1], fnr[i] - fpr[i]
    w = a0 / (a0 - a1)
    return 100 * float(fpr[i - 1] + w * (fpr[i] - fpr[i - 1]))


def similarities(t: pd.DataFrame, ckpt) -> np.ndarray:
    model, ck = SY.load(ckpt)
    cfg = ck["config"]
    fz = np.zeros((len(t), model.face.out_dim), np.float32)
    vz = np.zeros((len(t), model.voice.out_dim), np.float32)
    for col, enc, tower, z in (("face", cfg["face"], model.face, fz), ("voice", cfg["voice"], model.voice, vz)):
        for src in t[f"{col}_source"].unique():
            m = (t[f"{col}_source"] == src).to_numpy()
            u = t[f"{col}_sha1"][m].unique()
            e = SY.project(tower, D.features(src, enc, u).astype(np.float32))
            z[m] = e[pd.Index(u).get_indexer(t[f"{col}_sha1"][m])]
    track = t.cell.str.split("/").str[1].to_numpy()
    return SC.score_pairs(cfg["score"], tuple(ck["age_map"]), fz, vz, track, t.face_source.to_numpy(),
                          t.face_sha1.to_numpy(), t.voice_source.to_numpy(), t.voice_sha1.to_numpy())


def report(t: pd.DataFrame, sim: np.ndarray) -> pd.DataFrame:
    y = t.label.to_numpy().astype(int)
    lst = t.cell.to_numpy()
    rows = []
    for c in np.unique(lst):
        m = lst == c
        grp, track = c.split("/")
        dom, cond = re.match(r"val_(\w+?)_(heard|unheard)_l\d+", grp).groups()
        rows.append((NAMES[dom], cond, track, eer(sim[m], y[m]), int(m.sum())))
    per_list = pd.DataFrame(rows, columns=["data", "speech", "track", "eer", "pairs"])
    g = per_list.groupby(["data", "speech", "track"]).agg(eer=("eer", "mean"), lists=("eer", "size"),
                                                          pairs=("pairs", "sum")).reset_index()
    return g


def summary(g: pd.DataFrame) -> dict[str, float]:
    out = {}
    for track in D.TRACKS:
        x = g[g.track == track]
        out[track] = float(np.mean([x[x.speech == "heard"].eer.mean(), x[x.speech == "unheard"].eer.mean()]))
    out["mean"] = float(np.mean([out[t] for t in D.TRACKS]))
    return out


def main() -> None:
    from fvmatch import train as T

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="held-out checkpoint (default: train it)")
    a = ap.parse_args()
    out = paths.work() / "validation"
    out.mkdir(parents=True, exist_ok=True)
    t = SP.validation_lists()
    ckpt = a.ckpt
    if ckpt is None:
        cfg = T.load_config()
        fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
        model, _ = T.fit(cfg, fbank, vbank, set(SP.validation_ids()), seed=cfg.get("seed", 0))
        ckpt = SY.save(model, cfg, out / "model_heldout.pt", held_out=True)
    sim = similarities(t, ckpt)
    np.save(out / "similarities.npy", sim.astype(np.float32))
    g = report(t, sim)
    g.to_csv(out / "report.csv", index=False)
    pd.set_option("display.width", 200)
    print(g.pivot_table(index=["data", "speech"], columns="track", values="eer").round(2).to_string())
    print({k: round(v, 2) for k, v in summary(g).items()})


if __name__ == "__main__":
    main()
