"""Resumable downloads of the public training archives, with integrity checks.

    python -m fvmatch.download.archives [--only NAME ...] [--list]

FLAG 2027 challenge data: distributed by the organisers to registered teams. Place the extracted folders under
<data root>/raw/challenge/ (train_set/, dev_set/ and the evaluation list folders) together with the organisers'
gender file meta_file_train_set.csv. Nothing is downloaded for it here.

Public sources:
  MAV-Celeb v1 / v2 / v3   train data from the MAV-Celeb Google Drive linked by the dataset site
                           (https://mavceleb.github.io/dataset/); checked by size
  VoxCeleb2 dev / test     mp4 zips, https://huggingface.co/datasets/ProgramComputer/voxceleb (CC-BY-4.0); sha256
                           of the Hub's LFS pointer where it describes the served object, zip directory always
  VoxCeleb1 test           wav and txt (face tracks) zips, same Hugging Face dataset
  VoxBlink2 annotations    vb2_meta.tar.gz and asr_res.tar.gz from the authors' release (https://voxblink2.github.io/),
                           placed in <data root>/raw/youtube/_meta/; media are then fetched with fvmatch.download.youtube
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from fvmatch import paths

HF_REPO = "ProgramComputer/voxceleb"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main/"
DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


@dataclass(frozen=True)
class Item:
    name: str  # local file name under raw/<group>/
    group: str
    url: str
    size: int | None = None  # known size (Drive); Hugging Face sizes come from the API
    hf_path: str | None = None


def drive(name: str, group: str, file_id: str, size: int) -> Item:
    return Item(name, group, DRIVE.format(file_id), size)


def hf(path: str) -> Item:
    return Item(Path(path).name, Path(path).parts[0], HF_RESOLVE + path, None, path)


ITEMS: list[Item] = [
    drive("mavceleb_v1_train.zip", "mavceleb", "1TwjKmLp4zCYc0Cs_WmWBkOFuhlbVe8Iw", 11301778303),
    drive("mavceleb_v2_complete.zip", "mavceleb", "1OY2x3G6JnA7g779CADhA3FCCrrrL0gSE", 13477476090),
    drive("mavceleb_v3_tran.zip", "mavceleb", "1ZH3JVBEMtEmfKc24EZ7R1ZWXf4hZIkgq", 1693351345),
    hf("vox2/vox2_meta.csv"),
    hf("vox2/vox2_test_mp4.zip"),
    *[hf(f"vox2/vox2_mp4_{k}.zip") for k in range(1, 7)],
    hf("vox1/vox1_meta.csv"),
    hf("vox1/vox1_test_txt.zip"),
    hf("vox1/vox1_test_wav.zip"),
]


def hf_listing() -> dict[str, dict]:
    out = {}
    for d in ("vox1", "vox2"):
        with urllib.request.urlopen(HF_TREE + d, timeout=60) as r:
            out.update({f["path"]: f for f in json.load(r)})
    return out


DRIVE_CHUNK = 64 * 2**20
RETRY_DEFERRED_S = 3600


class Deferred(Exception):
    """Temporary refusal (Drive download quota): try again later, keep going with other files."""


def fetch_drive_chunked(url: str, dst: Path, size: int, log) -> None:
    """Google Drive answers a whole-file request for large files with a 'Quota exceeded' page but serves byte
    ranges. Append 64 MB ranges; a chunk is kept only if it has exactly the requested length."""
    tmp = dst.with_suffix(dst.suffix + ".chunk")
    fails = 0
    while (have := dst.stat().st_size if dst.exists() else 0) < size:
        end = min(have + DRIVE_CHUNK, size) - 1
        rc = subprocess.run(["curl", "-sSL", "--fail", "-r", f"{have}-{end}", "-o", str(tmp), url]).returncode
        got = tmp.stat().st_size if tmp.exists() else 0
        if rc == 0 and got == end - have + 1:
            with open(dst, "ab") as out, open(tmp, "rb") as src:
                shutil.copyfileobj(src, out)
            fails = 0
        else:
            fails += 1
            log(f"{dst.name}: chunk {have}-{end} failed (rc={rc}, {got} bytes), retry {fails}")
            if fails >= 3:
                raise Deferred(f"{dst.name}: Drive refuses ranges (quota); deferred")
            time.sleep(10 * fails)
        tmp.unlink(missing_ok=True)


def served_size(url: str) -> int | None:
    """Content-Length of what the CDN actually serves (after redirects)."""
    out = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True).stdout
    sizes = [int(ln.split(":", 1)[1]) for ln in out.splitlines() if ln.lower().startswith("content-length:")]
    return sizes[-1] if sizes else None


def zip_check(path: Path) -> int:
    import zipfile

    with zipfile.ZipFile(path) as zf:
        return len(zf.infolist())


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch(item: Item, meta: dict | None, log) -> dict:
    dst = paths.raw() / item.group / item.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = item.size if item.size is not None else (meta or {}).get("size")
    sha = ((meta or {}).get("lfs") or {}).get("oid")
    note = ""
    if item.hf_path:
        # vox2_mp4_1.zip: the Hub listing reports a smaller size than the joined zip the CDN serves; trust the
        # served size (the listed sha256 then describes another object and is not used; zip CRCs are checked on read)
        real = served_size(item.url)
        if real is not None and real != size:
            note = f"listing size {size} differs from served size {real}; sha256 not checkable"
            size, sha = real, None
    ok_marker = dst.with_suffix(dst.suffix + ".ok")
    if ok_marker.exists() and dst.exists() and dst.stat().st_size == size:
        return {"name": item.name, "status": "already verified"}
    t0 = time.time()
    if "drive.usercontent.google.com" in item.url and size:
        fetch_drive_chunked(item.url, dst, size, log)
    tries = 0
    while not (dst.exists() and size is not None and dst.stat().st_size >= size):
        tries += 1
        cmd = ["curl", "-sSL", "--fail", "-C", "-", "--retry", "20", "--retry-all-errors", "--retry-delay", "5",
               "--speed-limit", "100000", "--speed-time", "120", "-o", str(dst), item.url]
        rc = subprocess.run(cmd).returncode
        have = dst.stat().st_size if dst.exists() else 0
        log(f"{item.name}: curl rc={rc}, {have / 1e9:.2f}/{(size or 0) / 1e9:.2f} GB, try {tries}")
        if size is None and rc == 0:
            break
        if tries > 200:
            raise RuntimeError(f"{item.name}: gave up after {tries} tries")
        if rc != 0:
            time.sleep(10)
    have = dst.stat().st_size
    if size is not None and have != size:
        raise RuntimeError(f"{item.name}: size {have} != expected {size}")
    if sha and sha256_file(dst) != sha:
        raise RuntimeError(f"{item.name}: sha256 differs from the published {sha}")
    entries = zip_check(dst) if dst.suffix == ".zip" else None
    ok_marker.write_text(json.dumps({"size": have, "sha256": sha, "url": item.url, "zip_entries": entries, "note": note}))
    return {"name": item.name, "status": "ok", "gb": round(have / 1e9, 2), "zip_entries": entries,
            "minutes": round((time.time() - t0) / 60, 1), "sha256_checked": bool(sha), "note": note}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    items = [i for i in ITEMS if not a.only or i.name in a.only]
    listing = hf_listing() if any(i.hf_path for i in items) else {}
    if a.list:
        for i in items:
            m = listing.get(i.hf_path or "", {})
            print(f"{i.group:10s} {i.name:28s} {(i.size or m.get('size', 0)) / 1e9:7.2f} GB")
        return 0
    logf = paths.logs() / "download.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(logf, "a") as fh:
            fh.write(line + "\n")

    todo = list(items)
    while todo:
        deferred = []
        for i in todo:
            log(f"start {i.group}/{i.name}")
            try:
                res = fetch(i, listing.get(i.hf_path) if i.hf_path else None, log)
            except Deferred as e:
                log(str(e))
                deferred.append(i)
                continue
            log(f"done {json.dumps(res)}")
        todo = deferred
        if todo:
            log(f"{len(todo)} deferred file(s); retrying in {RETRY_DEFERRED_S} s")
            time.sleep(RETRY_DEFERRED_S)
    return 0


if __name__ == "__main__":
    sys.exit(main())
