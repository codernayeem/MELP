"""Validation split of the TRAINING data and validation trial lists.

Validation identities: a fixed, gender-stratified random subset of the training identities of each dataset
(14 FLAG, 12 MAV-Celeb v1, 16 MAV-Celeb v2, 10 MAV-Celeb v3, 300 VoxCeleb2 dev, 150 VoxBlink2). They are left out of
training when the system is validated (fvmatch.validate) and of the age calibration of the scorer.

Validation lists imitate the test lists: each list holds the pairs of K = 10 validation identities, about half of
them positive, faces are used about once, and voices are reused at the rate of the FLAG training pairs (0.62 unique
voices per pair). Positives pair a voice with a face of the same video where the dataset has video ids. On the
gender track, negatives pair a voice with a face of the same gender. Lists are grouped by dataset (FLAG, MAV-Celeb,
VoxCeleb2 dev, VoxBlink2) and by speech language: heard = English, unheard = any other language (there is no
Bengali speech in the training data).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from fvmatch import data as D
from fvmatch import paths

HOLDOUT = {"flag": 14, "mavv1": 12, "mavv2": 16, "mavv3": 10, "vox2dev": 300, "voxblink2": 150}
K_IDS, LISTS, NPOS = 10, 20, 100
VOICE_REUSE = 4029 / 6485  # unique voices per pair in the FLAG training pairs


@lru_cache(maxsize=1)
def validation_ids() -> frozenset[str]:
    rng = np.random.default_rng(0)
    g = D.identity_gender()
    rt = D.rows_table("voice")
    out: set[str] = set()
    for key, n in HOLDOUT.items():
        if key == "flag":
            ids = sorted(rt[rt.source == "challenge"].identity.unique())
        elif key == "vox2dev":
            ids = sorted(rt[rt.source.str.startswith("vox2dev")].identity.unique())
        else:
            ids = sorted(rt[rt.source == key].identity.unique())
        for sex in ("m", "f"):
            pool = [i for i in ids if g.get(i) == sex]
            k = round(n * len(pool) / max(len(ids), 1))
            out.update(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
    return frozenset(out)


def _dom(source: str) -> str:
    return "vb2" if source == "voxblink2" else D.domain(source)


def validation_lists() -> pd.DataFrame:
    """cell, face_source, face_sha1, voice_source, voice_sha1, label (cached in work/validation_lists.parquet).
    cell = val_<domain>_<heard|unheard>_l<k>/<track>."""
    out = paths.work() / "validation_lists.parquet"
    if out.exists():
        return pd.read_parquet(out)
    rng = np.random.default_rng(2027)
    held = validation_ids()
    g = D.identity_gender()
    fr, vr = D.rows_table("face"), D.rows_table("voice")
    fr = fr[fr.identity.isin(held)].assign(dom=lambda d: d.source.map(_dom))
    vr = vr[vr.identity.isin(held)].assign(dom=lambda d: d.source.map(_dom))
    rows = []
    for d in ("flag", "mav", "vox", "vb2"):
        for cond, eng in (("heard", True), ("unheard", False)):
            v = vr[(vr.dom == d) & (vr.english == eng)]
            f = fr[(fr.dom == d) & fr.identity.isin(set(v.identity))]
            ids = np.array(sorted(set(v.identity) & set(f.identity)))
            if len(ids) < K_IDS:
                continue
            fby = {i: x for i, x in f.groupby("identity")}
            vby = {i: x for i, x in v.groupby("identity")}
            for track in D.TRACKS:
                for li in range(LISTS):
                    L = rng.choice(ids, K_IDS, replace=False)
                    sex = {i: g.get(i) for i in L}
                    if track == "gender" and min(sum(s == x for s in sex.values()) for x in ("m", "f")) == 1:
                        L = rng.choice(ids, K_IDS, replace=False)  # one retry; a lone gender gets no negatives
                        sex = {i: g.get(i) for i in L}
                    pool = pd.concat([vby[i] for i in L])
                    nv = min(len(pool), int(VOICE_REUSE * 2 * NPOS))
                    vs = pool.iloc[rng.choice(len(pool), nv, replace=False)]
                    if nv < 2 * NPOS:
                        vs = vs.iloc[np.concatenate([np.arange(nv), rng.choice(nv, 2 * NPOS - nv, replace=True)])]
                    vs = vs.iloc[rng.permutation(len(vs))]
                    used = set()
                    for k, (_, vrow) in enumerate(vs.iterrows()):
                        me, pos = vrow.identity, k < NPOS
                        if pos:
                            cand = fby[me]
                            same = cand[cand.video == vrow.video] if d != "flag" else cand.iloc[:0]
                            cand = same if len(same) else cand
                        else:
                            others = [i for i in L if i != me and (track == "no_gender" or sex[i] == sex[me])]
                            if not others:
                                continue
                            cand = fby[rng.choice(others)]
                        free = cand[~cand.sha1.isin(used)]
                        frow = (free if len(free) else cand).iloc[rng.integers(len(free) if len(free) else len(cand))]
                        used.add(frow.sha1)
                        rows.append((f"val_{d}_{cond}_l{li:02d}/{track}", frow.source, frow.sha1, vrow.source,
                                     vrow.sha1, int(pos)))
    t = pd.DataFrame(rows, columns=["cell", "face_source", "face_sha1", "voice_source", "voice_sha1", "label"])
    t.to_parquet(out)
    return t
