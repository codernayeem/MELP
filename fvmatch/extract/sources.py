"""Item manifests: one row per media item of a feature source.

Columns: uid (unique within the source), modality ('face' | 'voice' | 'av'), loader ('file' | 'zip'), ref (file
path or zip member), container (zip path or ''), sha1 ('' = computed from the bytes by the worker), external (bool:
run the language-ID filter), plus metadata columns carried into the item tables (identity, video, lang_folder, ...).

Sources:
  challenge        FLAG 2027 training set (faces and voices of train_English.txt), one row per unique file content
  mavv1/2/3        MAV-Celeb v1 / v2 / v3 train data (faces jpg + voices wav) from the zips; Bengali folders skipped
  vox2test         VoxCeleb2 test mp4, every utterance (face = middle frame, voice = audio track)
  vox2dev_<k>      VoxCeleb2 dev mp4, every utterance of zip vox2_mp4_<k>.zip
  vox1test         VoxCeleb1 test (official wav; faces fetched from YouTube, fvmatch.download.youtube)
  voxblink2        VoxBlink2 segments fetched from YouTube (fvmatch.download.youtube)
  lists_<name>     every file named by FLAG-style list files of a registered folder (fvmatch.submit register)
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

from fvmatch import paths

COLUMNS = ["uid", "modality", "loader", "ref", "container", "sha1", "external"]
VOX2DEV = [f"vox2dev_{k}" for k in range(1, 7)]
ALL_SOURCES = ["challenge", "mavv1", "mavv2", "mavv3", "vox2test", *VOX2DEV, "vox1test", "voxblink2"]


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = ""
    if df.uid.duplicated().any():
        raise ValueError(f"duplicate uids, e.g. {df.uid[df.uid.duplicated()].head(3).tolist()}")
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]]


def challenge() -> pd.DataFrame:
    """train_English.txt lines: <pair_id> <label> <voice> <face> <identity> <class>."""
    lst = paths.challenge() / "train_set" / "train_set" / "train_English.txt"
    df = pd.read_csv(lst, sep=" ", header=None, names=["pair_id", "label", "voice", "face", "identity", "cls"])
    gender = pd.read_csv(paths.challenge() / "meta_file_train_set.csv", header=None, names=["identity", "gender"])
    gender = dict(zip(gender.identity, gender.gender))
    rows, seen = [], set()
    for mod in ("face", "voice"):
        for rel, ident in zip(df[mod], df.identity):
            p = lst.parent / rel
            sha = hashlib.sha1(p.read_bytes()).hexdigest()
            if (mod, sha) in seen:
                continue
            seen.add((mod, sha))
            rows.append({"uid": f"{mod}:{rel}", "modality": mod, "loader": "file", "ref": str(p), "sha1": sha,
                         "external": False, "split": "train", "identity": ident, "gender": gender.get(ident, "")})
    return _frame(rows)


def _zip_members(zpath: Path, exts: tuple[str, ...]) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(zpath) as zf:
        return [i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(exts)]


def mavceleb(version: str) -> pd.DataFrame:
    """faces/<lang>/<id>/<video>/*.jpg and voices/<lang>/<id>/<video>/*.wav (identity = the idNNNN path part)."""
    name = {"v1": "mavceleb_v1_train.zip", "v2": "mavceleb_v2_complete.zip", "v3": "mavceleb_v3_tran.zip"}[version]
    z = paths.raw() / "mavceleb" / name
    rows = []
    for i in _zip_members(z, (".jpg", ".jpeg", ".png", ".wav")):
        p = PurePosixPath(i.filename)
        mod = "voice" if p.suffix.lower() == ".wav" else "face"
        ident = next((x for x in p.parts if x.startswith("id") and x[2:].isdigit()), "")
        lang = next((x for x in p.parts if x.lower() in {"english", "urdu", "german", "hindi"}), "")
        if any(x.lower() in {"bengali", "bangla"} for x in p.parts):
            continue  # never Bengali speech or its paired faces
        rows.append({"uid": i.filename, "modality": mod, "loader": "zip", "ref": i.filename, "container": str(z),
                     "external": True, "identity": f"mav{version}_{ident}", "lang_folder": lang,
                     "video": p.parts[-2] if len(p.parts) > 2 else ""})
    return _frame(rows)


def vox2(zip_name: str, prefix: str) -> pd.DataFrame:
    z = paths.raw() / "vox2" / zip_name
    rows = []
    for i in _zip_members(z, (".mp4",)):
        parts = PurePosixPath(i.filename).parts  # .../idXXXXX/<video>/<clip>.mp4
        rows.append({"uid": i.filename, "modality": "av", "loader": "zip", "ref": i.filename, "container": str(z),
                     "external": True, "identity": f"{prefix}_{parts[-3]}", "video": parts[-2],
                     "clip": PurePosixPath(parts[-1]).stem})
    return _frame(rows)


def lists(source: str) -> pd.DataFrame:
    """One row per unique file content named by the lists (lines '<pair_id> <voice> <face>', paths relative to the
    list's folder). No language ID and no drops: test inputs are only embedded."""
    from fvmatch.submit import list_files, list_root, parse_line

    root = list_root(source)
    seen: dict[tuple[str, str], dict] = {}
    for track, name, f in list_files(root):
        for line in f.read_text().split("\n"):
            if not line.strip():
                continue
            _, voice, face = parse_line(line)
            for mod, rel in (("voice", voice), ("face", face)):
                path = f.parent / rel
                sha = hashlib.sha1(path.read_bytes()).hexdigest()
                rel_uid = path.relative_to(root) if path.is_relative_to(root) else path
                r = seen.setdefault((mod, sha), {"uid": f"{mod}:{rel_uid}", "modality": mod,
                                                 "loader": "file", "ref": str(path), "sha1": sha, "external": False,
                                                 "split": "test", "lists": set()})
                r["lists"].add(f"{track}/{name}")
    return _frame([{**r, "lists": ",".join(sorted(r["lists"]))} for r in seen.values()])


def build(source: str) -> pd.DataFrame:
    if source.startswith("lists_"):
        return lists(source)
    if source == "challenge":
        return challenge()
    if source in ("mavv1", "mavv2", "mavv3"):
        return mavceleb(source[-2:])
    if source == "vox2test":
        return vox2("vox2_test_mp4.zip", "vox2test")
    if source.startswith("vox2dev_"):
        return vox2(f"vox2_mp4_{int(source.split('_')[1])}.zip", "vox2dev")
    if source in ("vox1test", "voxblink2"):
        from fvmatch.download.youtube import manifest

        return _frame(manifest(source).to_dict("records"))
    raise ValueError(source)
