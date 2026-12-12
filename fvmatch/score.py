"""Pair scores. Every trial is scored on its own from its two files; no statistic of any test list is used.

score(face, voice) = cos(face tower(face), voice tower(voice))
                   + w_g[track] * P(same gender)
                   + w_a[track] * (-|age(face) - (a0 + b * age(voice))| / 10)

P(same gender) = pm_f * pm_v + (1 - pm_f) * (1 - pm_v), with P(male) of the face from MiVOLO v2 and of the voice
from the audeering wav2vec2 age/gender model; age(face) from MiVOLO v2 and age(voice) from the audeering model,
mapped to the face-age scale by the linear fit (a0, b) on per-identity mean ages of training identities (frozen in
the checkpoint statistics). The weights depend only on the track of the list (gender / no_gender), which is part of
the list definition; nothing depends on the list language. Missing attributes contribute 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fvmatch import data as D


def age_calibration(held: set[str], per_id: int = 20) -> tuple[float, float]:
    """(a0, b): face age ~ a0 + b * voice age, fitted on per-identity mean ages of training identities outside
    `held` (up to per_id random rows per identity and modality)."""
    means = []
    for mod, enc_col in (("face", D.FACE_AGE), ("voice", D.VOICE_AGE)):
        rt = D.rows_table(mod)
        tr = rt[~rt.identity.isin(held)].sample(frac=1, random_state=0).groupby("identity").head(per_id)
        a = D.attribute_rows(tr.source.to_numpy(), tr.sha1.to_numpy(), enc_col)
        means.append(pd.Series(a, index=tr.identity.to_numpy()).groupby(level=0).mean())
    fm, vm = means
    j = fm.index.intersection(vm.index)
    b, a0 = np.polyfit(vm[j].to_numpy(), fm[j].to_numpy(), 1)
    return float(a0), float(b)


def _per_track(w, track: np.ndarray, dtype) -> np.ndarray:
    if not isinstance(w, dict):
        w = {t: w for t in D.TRACKS}
    if set(w) - set(D.TRACKS):
        raise ValueError(f"cue weights may depend on the track only, got keys {sorted(w)}")
    return np.array([w.get(t, 0.0) for t in track], dtype)


def score_pairs(scfg: dict, calib: tuple[float, float], fz: np.ndarray, vz: np.ndarray, track, fsrc, fsha,
                vsrc, vsha) -> np.ndarray:
    """fz, vz: float32 tower embeddings of each pair's face and voice (rows aligned with the pairs);
    track, *src, *sha: per pair. Returns similarity (higher = same person)."""
    track, fsrc, fsha, vsrc, vsha = (np.asarray(x) for x in (track, fsrc, fsha, vsrc, vsha))
    s = (fz * vz).sum(1)
    ga = scfg.get("gender_agree")
    if ga:
        pf = D.attribute_rows(fsrc, fsha, D.FACE_PMALE)
        pv = D.attribute_rows(vsrc, vsha, D.VOICE_PMALE)
        same = np.nan_to_num(pf * pv + (1 - pf) * (1 - pv), nan=0.5)
        s = s + _per_track(ga["w"], track, np.float32) * same
    aa = scfg.get("age_agree")
    if aa:
        fa = D.attribute_rows(fsrc, fsha, D.FACE_AGE)
        va = calib[0] + calib[1] * D.attribute_rows(vsrc, vsha, D.VOICE_AGE)
        s = s + _per_track(aa["w"], track, np.float64) * np.nan_to_num(-np.abs(fa - va) / 10.0)
    return np.asarray(s, np.float64)
