"""Score FLAG-style trial lists and write the submission zip.

    python -m fvmatch.submit register NAME ROOT   # ROOT/<track>/<Lang>_<anything>.txt, lines '<pair_id> <voice> <face>'
    python -m fvmatch.submit extract NAME         # embed every listed file (feature source lists_NAME, GPU)
    python -m fvmatch.submit score NAME --out submission.zip [--ckpt checkpoints/model.pt]

Every file is embedded on its own by the frozen pretrained encoders and every pair is scored on its own by the frozen
system (fvmatch.score): nothing is fitted, normalised or selected on the lists.

Zip layout (challenge format): <track>/sub_score_v4_English_heard.txt and <track>/sub_score_v4_Bangla_unheard.txt for
track in no_gender, gender; one line '<pair_id> <score>' per pair in list order. The challenge scorer reads a LOWER
score as more likely the same person, so the zip holds the negated similarity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from fvmatch import paths
from fvmatch import system as SY

SCORE_SIGN = -1  # submitted score = SCORE_SIGN * similarity (lower = same person for the challenge scorer)
HEARD = {"English": "heard", "Bangla": "unheard"}
LISTS = [(t, lang) for t in ("no_gender", "gender") for lang in ("English", "Bangla")]
REGISTRY = "list_sources.json"


def source_of(name: str) -> str:
    return f"lists_{name}"


def list_root(source: str) -> Path:
    reg = paths.work() / REGISTRY
    roots = json.loads(reg.read_text()) if reg.exists() else {}
    if source not in roots:
        raise ValueError(f"{source} is not registered (python -m fvmatch.submit register NAME ROOT)")
    return Path(roots[source])


def list_files(root: Path) -> list[tuple[str, str, Path]]:
    """(track, list name, file) of every list under root: <track>/<name>.txt."""
    return [(f.parent.name, f.stem, f) for f in sorted(root.glob("*/*.txt"))]


def parse_line(line: str) -> tuple[str, str, str]:
    """'<pair_id> <voice> <face>' -> (pair_id, voice, face). The distributed evaluation list gender/English_valid.txt
    writes each face path with a space for the last slash ('English_valid/faces 00000.jpg'); a line with four fields
    is read as that path (the two last fields joined by '/')."""
    f = line.split()
    if len(f) == 4:
        f = [f[0], f[1], f"{f[2]}/{f[3]}"]
    if len(f) != 3:
        raise ValueError(f"cannot read list line: {line!r}")
    return f[0], f[1], f[2]


def register(name: str, root: str) -> None:
    rootp = Path(root).resolve()
    found = list_files(rootp)
    if not found:
        raise FileNotFoundError(f"no <track>/<list>.txt under {rootp}")
    reg_p = paths.work() / REGISTRY
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else {}
    reg[source_of(name)] = str(rootp)
    reg_p.write_text(json.dumps(reg, indent=1))
    for track, lst, f in found:
        print(f"{track}/{lst}: {sum(1 for x in f.read_text().split(chr(10)) if x.strip())} pairs")


def pairs(name: str) -> pd.DataFrame:
    """pair_id, track, lang, row_in_list, face_sha1, voice_sha1 (lang = list name before '_')."""

    @cache
    def sha(path: str) -> str:  # by content: lists may hold copies of one file under several paths
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()

    rows = []
    for track, lst, f in list_files(list_root(source_of(name))):
        for i, line in enumerate(x for x in f.read_text().split("\n") if x.strip()):
            pid, voice, face = parse_line(line)
            rows.append((pid, track, lst.split("_")[0], i, sha(str(f.parent / face)), sha(str(f.parent / voice))))
    df = pd.DataFrame(rows, columns=["pair_id", "track", "lang", "row_in_list", "face_sha1", "voice_sha1"])
    if df.duplicated(["track", "lang", "pair_id"]).any():
        raise ValueError("duplicate pair_id inside a list")
    return df


def write_zip(sim: np.ndarray, p: pd.DataFrame, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    p = p.assign(sim=sim)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for track, lang in LISTS:
            g = p[(p.track == track) & (p.lang == lang)].sort_values("row_in_list")
            if g.empty:
                raise ValueError(f"no pairs for {track}/{lang}")
            v = SCORE_SIGN * g.sim.to_numpy(np.float64)
            if not np.isfinite(v).all():
                raise ValueError(f"{track}/{lang}: non-finite scores")
            zf.writestr(f"{track}/sub_score_v4_{lang}_{HEARD[lang]}.txt",
                        "".join(f"{pid} {x:.6f}\n" for pid, x in zip(g.pair_id, v, strict=True)))
    return out


def extract(name: str, workers: int = 6) -> None:
    from fvmatch.extract.run import PASSES

    for p in [*PASSES, "finalize"]:
        cmd = [sys.executable, "-m", "fvmatch.extract.run", source_of(name), "--pass", p]
        if p != "finalize":
            cmd += ["--workers", str(workers)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=paths.REPO)


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("register")
    r.add_argument("name")
    r.add_argument("root")
    x = sp.add_parser("extract")
    x.add_argument("name")
    x.add_argument("--workers", type=int, default=6)
    s = sp.add_parser("score")
    s.add_argument("name")
    s.add_argument("--out", required=True)
    s.add_argument("--ckpt", default=str(SY.DEFAULT))
    a = ap.parse_args()
    if a.cmd == "register":
        register(a.name, a.root)
    elif a.cmd == "extract":
        extract(a.name, a.workers)
    else:
        p = pairs(a.name)
        sim = SY.score(p, source_of(a.name), a.ckpt)
        zp = write_zip(sim, p, Path(a.out))
        print(f"wrote {zp} ({len(p)} pairs: {p.groupby(['track', 'lang']).size().to_dict()})")


if __name__ == "__main__":
    main()
