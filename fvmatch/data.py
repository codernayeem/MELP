"""Training rows and embedding banks, keyed by file content (sha1).

A feature source is one dataset part after extraction (`fvmatch.extract`): features/<source>/<encoder>/ holds one
row per unique file content. A bank is one modality: the concatenation of the L2-normalised encoder blocks of every
training row, each block scaled by 1/sqrt(k) (k = number of encoders), stored as float16, plus a row table
(source, sha1, identity, english, video).

Training sources: the FLAG 2027 training set (`challenge`) and the public datasets listed in TRAIN_SOURCES. VoxBlink2
is used through the fixed list of segments in resources/voxblink2_rows.parquet.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from fvmatch import paths

VOX2DEV = [f"vox2dev_{k}" for k in range(1, 7)]
EXTERNAL = ["mavv1", "mavv2", "mavv3", "vox1test", "vox2test", *VOX2DEV, "voxblink2"]
TRAIN_SOURCES = ["challenge", *EXTERNAL]
ENGLISH_LID = ("en", "cy")  # VoxLingua107 labels much accented English as Welsh
TRACKS = ("no_gender", "gender")

# attribute caches (fixed pretrained predictors): (encoder, column)
FACE_AGE, FACE_PMALE = ("mivolo_v2", 0), ("mivolo_v2", 1)
VOICE_AGE, VOICE_PMALE = ("audeering_age_gender", 0), ("audeering_age_gender", 2)


# ---------------------------------------------------------------------------------------------------- caches
@lru_cache(maxsize=None)
def cache_index(source: str, encoder: str) -> pd.Series:
    """sha1 -> emb_row of one cache."""
    idx = pd.read_parquet(paths.features(source) / encoder / "index.parquet", columns=["sha1", "emb_row"])
    return pd.Series(idx.emb_row.to_numpy(), index=idx.sha1.to_numpy())


def cache_emb(source: str, encoder: str) -> np.ndarray:
    return np.load(paths.features(source) / encoder / "emb.npy", mmap_mode="r")


def cache_dim(encoder: str, source: str = "challenge") -> int:
    return cache_emb(source, encoder).shape[1]


def gather(source: str, encoder: str, sha1: np.ndarray) -> np.ndarray:
    """float32 L2-normalised rows of one encoder for the given sha1s. A few external rows (at most 1 in 10,000)
    whose media failed in one encoder get a zero block in that encoder."""
    rows = cache_index(source, encoder).reindex(sha1).to_numpy()
    miss = np.isnan(rows.astype(float))
    if miss.any():
        if source not in EXTERNAL or miss.sum() > max(1, len(rows) // 10000):
            raise KeyError(f"{source}/{encoder}: {miss.sum()} sha1 missing")
        print(f"note {source}/{encoder}: {miss.sum()} of {len(rows)} rows missing, zero block", flush=True)
    rows = np.where(miss, 0, rows).astype(np.int64)
    order = np.argsort(rows)
    x = np.empty((len(rows), cache_emb(source, encoder).shape[1]), np.float32)
    x[order] = cache_emb(source, encoder)[rows[order]]
    x[miss] = 0.0
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    return x


def features(source: str, encoders: list[str], sha1: np.ndarray) -> np.ndarray:
    """Concatenated L2-normalised encoder blocks, each scaled by 1/sqrt(k) so the whole vector has norm 1."""
    k = len(encoders)
    return np.concatenate([gather(source, e, sha1) / np.sqrt(k) for e in encoders], axis=1)


def attribute(source: str, enc_col: tuple[str, int], sha1: np.ndarray, missing: float = np.nan) -> np.ndarray:
    """One column of an attribute cache (age in years, or P(male)) per sha1."""
    enc, col = enc_col
    rows = cache_index(source, enc).reindex(sha1).to_numpy()
    ok = ~np.isnan(rows.astype(float))
    out = np.full(len(sha1), missing, np.float32)
    r = rows[ok].astype(np.int64)
    o = np.argsort(r)
    v = np.empty(len(r), np.float32)
    v[o] = cache_emb(source, enc)[r[o], col]
    out[ok] = v
    return out


def attribute_rows(sources: np.ndarray, sha1: np.ndarray, enc_col: tuple[str, int]) -> np.ndarray:
    out = np.full(len(sha1), np.nan, np.float32)
    for src in np.unique(sources):
        m = sources == src
        out[m] = attribute(src, enc_col, sha1[m])
    return out


# ---------------------------------------------------------------------------------------------------- row tables
def _items(source: str, modality: str) -> pd.DataFrame:
    return pd.read_parquet(paths.features(source) / f"items_{modality}.parquet")


def _english(df: pd.DataFrame, source: str) -> np.ndarray:
    """English speech or not, from dataset labels (MAV-Celeb language folders) or the language-ID label."""
    if source == "challenge":
        return np.ones(len(df), bool)
    if "lang_folder" in df and source.startswith("mav"):
        return (df.lang_folder == "English").to_numpy()
    if source == "voxblink2":  # only non-English VoxBlink2 segments are used
        return np.zeros(len(df), bool)
    if "lid" in df:
        return df.lid.fillna("").str[:2].isin(ENGLISH_LID).to_numpy()
    return np.ones(len(df), bool)


@lru_cache(maxsize=1)
def voxblink2_rows() -> dict[str, set]:
    t = pd.read_parquet(paths.RESOURCES / "voxblink2_rows.parquet")
    return {m: set(t.sha1[t.modality == m]) for m in ("face", "voice")}


@lru_cache(maxsize=None)
def rows_table(modality: str) -> pd.DataFrame:
    """Unique (source, sha1) rows of every training item of one modality, grouped by source in TRAIN_SOURCES
    order. FLAG identities are prefixed `flag_`; external identities carry their dataset prefix."""
    out = []
    for source in TRAIN_SOURCES:
        df = _items(source, modality)
        if "split" in df:
            df = df[df.split.fillna("train") == "train"]
        df = df.drop_duplicates("sha1")
        if source == "voxblink2":
            df = df[df.sha1.isin(voxblink2_rows()[modality])]
        ident = df.identity.astype(str)
        if source == "challenge":
            ident = "flag_" + ident
        out.append(pd.DataFrame({
            "source": source,
            "sha1": df.sha1.to_numpy(),
            "identity": ident.to_numpy(),
            "english": _english(df, source) if modality == "voice" else True,
            "video": df["video"].astype(str).to_numpy() if "video" in df else "",
        }))
    return pd.concat(out, ignore_index=True)


def flag_gender() -> dict[str, str]:
    """The organisers' gender labels of the 70 FLAG training identities."""
    g = pd.read_csv(paths.challenge() / "meta_file_train_set.csv", header=None, names=["identity", "gender"])
    return dict(zip(g.identity, g.gender))


@lru_cache(maxsize=None)
def identity_gender() -> pd.Series:
    """identity -> 'm' / 'f'. FLAG identities from the organisers' csv; external identities from the mean predicted
    P(male) of their face (MiVOLO) and voice (audeering) rows, computed automatically per identity."""
    g = {f"flag_{k}": v for k, v in flag_gender().items()}
    acc = []
    for modality, enc_col in (("face", FACE_PMALE), ("voice", VOICE_PMALE)):
        rt = rows_table(modality)
        for source in EXTERNAL:
            sub = rt[rt.source == source]
            acc.append(pd.DataFrame({"identity": sub.identity.to_numpy(),
                                     "p": attribute(source, enc_col, sub.sha1.to_numpy())}))
    pm = pd.concat(acc).groupby("identity").p.mean()
    for ident, p in pm.items():
        g.setdefault(ident, "m" if p >= 0.5 else "f")
    return pd.Series(g)


def source_group(source: str) -> str:
    """Sampling group of a source: flag, mavv1, mavv2, mavv3, vox1test, vox2test, vox2dev, voxblink2."""
    if source == "challenge":
        return "flag"
    return "vox2dev" if source.startswith("vox2dev") else source


def domain(source: str) -> str:
    if source == "challenge":
        return "flag"
    if source.startswith("mav"):
        return "mav"
    if source.startswith("vox2dev") or source == "voxblink2":
        return "vox"
    return "other"


# ---------------------------------------------------------------------------------------------------- banks
@dataclass
class Bank:
    x: np.ndarray  # float16 (rows, dim)
    rows: pd.DataFrame


_BANKS: dict = {}


def bank(modality: str, encoders: tuple[str, ...], cache: bool = False) -> Bank:
    """Training rows of one modality with concatenated features. Built in RAM (one modality: about 7 GB for the
    system's encoders); cache=True also keeps a copy in work/banks/ and reuses it."""
    rt = rows_table(modality)
    key = (modality, tuple(encoders), len(rt))
    if key in _BANKS:
        return _BANKS[key]
    path = paths.work() / "banks" / f"{modality}__{'+'.join(encoders)}__{len(rt)}.npy"
    if cache and path.exists():
        b = Bank(np.load(path, mmap_mode="r"), rt)
        _BANKS[key] = b
        return b
    dim = features(rt.source.iloc[0], list(encoders), rt.sha1.to_numpy()[:1]).shape[1]
    x = np.empty((len(rt), dim), np.float16)
    for source, sub in rt.groupby("source", sort=False):
        idx = sub.index.to_numpy()
        assert (np.diff(idx) == 1).all(), "rows_table must be contiguous per source"
        for a in range(0, len(idx), 50000):
            x[idx[a]: idx[a] + len(idx[a: a + 50000])] = features(source, list(encoders), sub.sha1.to_numpy()[a: a + 50000])
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    b = Bank(x, rt)
    _BANKS[key] = b
    return b
