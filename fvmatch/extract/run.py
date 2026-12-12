"""Embed every item of one feature source with the frozen pretrained encoders, resumably, one pass per model group.

    python -m fvmatch.extract.run <source> --pass all|voice|voice_attr|voice_w2v|voice_emo|voice_vb2|face|face_attr|face_clip|finalize
                                  [--limit N] [--workers 12]

Passes (each in its own process, so GPU memory is released in between):
  voice       external sources: VoxLingua107 language ID first; an item whose top-1 language is Bengali is DROPPED
              (face and voice); VoxCeleb2 dev keeps every non-English clip and a fixed 10% of the English ones (a
              function of the content hash). Then wespeaker_r293, wespeaker_r34, ecapa_sb.
  voice_attr  audeering_age_gender               voice_w2v   aud24_l6, aud24_l12, aud24_l18
  voice_emo   audemo_l6                          voice_vb2   vb2_samr100ft
  face        facenet, arcface_r100              face_attr   mivolo_v2
  face_clip   clip_vith14, farl_b16, pe_core_l14, metaclip2_g14
  finalize    parts -> features/<source>/<encoder>/{index.parquet, emb.npy (float16), meta.json} plus
              items_<pass>.parquet, dropped.parquet, errors.parquet

Voice passes after `voice` only see the items it kept (never Bengali). CPU worker processes read and decode items,
hash the bytes (sha1), resize images, and run VAD + segmenting + fbank. Parts are written every --part items to
features/<source>/_parts_<pass>/<k>/ and skipped on restart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fvmatch import paths
from fvmatch.extract import sources

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WATCHDOG_S = 600
PASSES = ("voice", "voice_attr", "voice_w2v", "voice_emo", "voice_vb2", "face", "face_attr", "face_clip")
MODALITY_OF = {p: p.split("_")[0] for p in PASSES}
SEGMENTED = ("voice", "voice_vb2")  # passes that embed canonical segments (fbank input)
ATTR_OUTPUTS = ("mivolo_v2", "audeering_age_gender")
_ZIPS: dict[str, zipfile.ZipFile] = {}


# ------------------------------------------------------------------------------------------------ worker side
def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def _read_bytes(row: dict) -> bytes:
    if row["loader"] == "zip":
        z = _ZIPS.get(row["container"])
        if z is None:
            z = _ZIPS[row["container"]] = zipfile.ZipFile(row["container"])
        return z.read(row["ref"])
    with open(row["ref"], "rb") as fh:
        return fh.read()


def load_item(job: tuple[dict, str]) -> dict:
    """Worker: decode what one pass needs from one manifest row. Never raises."""
    from fvmatch.extract.media import canonical_segments, decode_mp4, face_prep, fbank, load_audio_bytes, load_image_bytes

    row, which = job
    base = MODALITY_OF[which]
    out = {"uid": row["uid"], "error": ""}
    try:
        data = _read_bytes(row)
        out["sha1"] = row.get("sha1") or hashlib.sha1(data).hexdigest()
        rgb = wav = None
        if row["modality"] == "av":
            dec = decode_mp4(data, want_face=base == "face", want_voice=base == "voice")
            rgb, wav, out["n_frames"] = dec.get("rgb"), dec.get("wav"), dec.get("n_frames", 0)
        elif base == "face":
            rgb = load_image_bytes(data)
        else:
            wav = load_audio_bytes(data)
        if wav is not None:
            out["wav"], out["dur"] = wav, len(wav) / 16000
            if which in SEGMENTED:
                segs, st = canonical_segments(wav)
                out.update(st)
                out["segs"] = segs
                out["fbank"] = [fbank(x) for x in segs]
        if rgb is not None:
            out["img_h"], out["img_w"] = rgb.shape[:2]
            out["face"] = face_prep(rgb)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        for k in ("face", "wav", "segs", "fbank"):
            out.pop(k, None)
    return out


# ------------------------------------------------------------------------------------------------ part store
class PartStore:
    def __init__(self, root: Path, which: str):
        self.dir = root / f"_parts_{which}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def parts(self) -> list[Path]:
        return sorted(p for p in self.dir.iterdir() if p.is_dir() and (p / "DONE").exists())

    def done_uids(self) -> set[str]:
        done: set[str] = set()
        for p in self.parts():
            done.update(pd.read_parquet(p / "uids.parquet").uid)
        return done

    def table(self, kind: str) -> pd.DataFrame:
        tabs = [pd.read_parquet(p / f"{kind}.parquet") for p in self.parts() if (p / f"{kind}.parquet").exists()]
        return pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame(columns=["uid"])

    def write(self, rows: list[dict], out: dict, dropped: list, errors: list, uids: list) -> None:
        d = self.dir / f"{len(list(self.dir.iterdir())):06d}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        if rows:
            pd.DataFrame(rows).to_parquet(d / "items.parquet", index=False)
            for n, emb in out.items():
                np.save(d / f"e_{n}.npy", np.asarray(emb, np.float32 if n in ATTR_OUTPUTS else np.float16))
        if dropped:
            pd.DataFrame(dropped).to_parquet(d / "dropped.parquet", index=False)
        if errors:
            pd.DataFrame(errors).to_parquet(d / "errors.parquet", index=False)
        pd.DataFrame({"uid": uids}).to_parquet(d / "uids.parquet", index=False)
        for f in d.iterdir():  # data on disk before DONE
            with open(f, "rb") as fh:
                os.fsync(fh.fileno())
        (d / "DONE").write_text("ok")


class PartBuffer:
    def __init__(self):
        self.rows, self.dropped, self.errors, self.uids = [], [], [], []
        self.out: dict[str, list] = {}

    def add(self, res: dict) -> None:
        self.rows += res["rows"]
        self.dropped += res["dropped"]
        self.errors += res["errors"]
        self.uids += res["uids"]
        for n, emb in res["out"].items():
            self.out.setdefault(n, []).append(emb)

    def flush(self, store: PartStore) -> dict:
        store.write(self.rows, {n: np.concatenate(e) for n, e in self.out.items()}, self.dropped, self.errors,
                    self.uids)
        counts = {"items": len(self.rows), "dropped": len(self.dropped), "errors": len(self.errors)}
        self.__init__()
        return counts


# ------------------------------------------------------------------------------------------------ GPU side
ENGLISH_KEEP = {"vox2dev": 0.10}  # fraction of English clips kept (all non-English clips are kept)
ENGLISH_LIKE = {"en", "cy"}  # VoxLingua107 labels much accented English as Welsh


def english_fraction(source: str) -> float | None:
    return ENGLISH_KEEP.get(source.rsplit("_", 1)[0])


def is_english(label: str) -> bool:
    return label.split(":")[0].strip().lower() in ENGLISH_LIKE


def keep_english(sha1: str, fraction: float) -> bool:
    return int(sha1[:8], 16) / 0x100000000 < fraction


def is_bengali(label: str) -> bool:
    return label.split(":")[0].strip().lower() in {"bn", "bengali"}


def process(batch: list[dict], which: str, models: dict, external: bool) -> dict:
    from fvmatch.extract.common import TIMER

    errors = [{"uid": b["uid"], "error": b["error"], "pass": which} for b in batch if b["error"]]
    ok = [b for b in batch if not b["error"]]
    rows, out, dropped = [], {}, []
    if which == "voice":
        lid_of: dict[str, tuple[str, float]] = {}
        if external and ok:
            for b, r in zip(ok, TIMER("lid", models["lid"], [b["wav"] for b in ok]), strict=True):
                lid_of[b["uid"]] = r
            dropped = [{"uid": b["uid"], "sha1": b["sha1"], "lid": lid_of[b["uid"]][0], "p_bn": lid_of[b["uid"]][1],
                        "reason": "bengali_lid"} for b in ok if is_bengali(lid_of[b["uid"]][0])]
            ok = [b for b in ok if not is_bengali(lid_of[b["uid"]][0])]
            frac = models.get("english_fraction")
            if frac is not None:
                gone = [b for b in ok if is_english(lid_of[b["uid"]][0]) and not keep_english(b["sha1"], frac)]
                dropped += [{"uid": b["uid"], "sha1": b["sha1"], "lid": lid_of[b["uid"]][0],
                             "p_bn": lid_of[b["uid"]][1], "reason": "english_sampled"} for b in gone]
                ok = [b for b in ok if b not in gone]
        if ok:
            out = models["voice"](ok)
            for b in ok:
                lab, pbn = lid_of.get(b["uid"], ("", float("nan")))
                rows.append({"uid": b["uid"], "sha1": b["sha1"], "dur": b["dur"], "speech": b["speech"],
                             "n_win": b["n_win"], "lid": lab, "p_bn": pbn})
    elif ok:
        if which.startswith("voice"):
            out = models[which](ok)
        elif which == "face":
            out = models[which]([b["face"] for b in ok])
        else:
            out = models[which]([b["face"] for b in ok])
        for b in ok:
            r = {"uid": b["uid"], "sha1": b["sha1"]}
            if which.startswith("voice"):
                r["dur"] = b.get("dur", float("nan"))
            else:
                r.update(img_h=b.get("img_h", 0), img_w=b.get("img_w", 0))
                if which == "face":
                    r.update(n_frames=b.get("n_frames", 0), aligned=b["face"]["aligned"])
            rows.append(r)
    return {"rows": rows, "out": out, "dropped": dropped, "errors": errors, "uids": [b["uid"] for b in batch]}


def load_models(which: str, external: bool) -> tuple[dict, dict]:
    from fvmatch.extract.common import cap_gpu_memory

    cap_gpu_memory()
    if which == "voice":
        from fvmatch.extract.voice import LangId, VoiceGPU

        v = VoiceGPU()
        models = {"voice": v}
        if external:
            models["lid"] = LangId()
        return models, v.meta
    if which == "voice_attr":
        from fvmatch.extract.attributes import VoiceAttrGPU as M
    elif which == "voice_w2v":
        from fvmatch.extract.w2v import VoiceW2VGPU as M
    elif which == "voice_emo":
        from fvmatch.extract.w2v import VoiceEmotionGPU as M
    elif which == "voice_vb2":
        from fvmatch.extract.vb2 import VoiceVB2GPU as M
    elif which == "face":
        from fvmatch.extract.face import FaceGPU as M
    elif which == "face_attr":
        from fvmatch.extract.attributes import FaceAttrGPU as M
    elif which == "face_clip":
        from fvmatch.extract.clip import FaceClipGPU as M
    else:
        raise ValueError(which)
    m = M()
    return {which: m}, m.meta


def sampled_out(source: str, root: Path) -> set[str]:
    """uids of English items the VoxCeleb2 dev sampling rule removes (from the voice pass's language labels)."""
    frac = english_fraction(source)
    if frac is None:
        return set()
    v = PartStore(root, "voice").table("items")
    if not len(v) or "lid" not in v:
        return set()
    drop = v.lid.map(lambda x: isinstance(x, str) and is_english(x)) & ~v.sha1.map(lambda h: keep_english(h, frac))
    return set(v.uid[drop])


def run_pass(source: str, which: str, manifest: pd.DataFrame, a, say) -> None:
    root = paths.features(source)
    store = PartStore(root, which)
    external = bool(manifest.external.any())
    wanted = manifest[manifest.modality.isin((MODALITY_OF[which], "av"))]
    skip = store.done_uids()
    if which != "voice" and external:
        need = set(manifest.uid[manifest.modality.isin(("voice", "av"))])
        if not need <= PartStore(root, "voice").done_uids():
            raise RuntimeError(f"{source}: run the voice pass (language ID) before the {which} pass")
        # items the voice pass dropped (Bengali, sampled-out English) are never embedded by any other pass
        skip |= set(PartStore(root, "voice").table("dropped").uid) | sampled_out(source, root)
    todo = wanted[~wanted.uid.isin(skip)]
    if which == "face_clip":  # one item per face content, only faces the face pass kept
        kept = PartStore(root, "face").table("items")[["uid", "sha1"]].drop_duplicates("sha1")
        todo = todo[todo.uid.isin(set(kept.uid))]
    say(f"[{which}] {len(wanted)} items, {len(wanted) - len(todo)} done or dropped, {len(todo)} to do")
    if not len(todo):
        return
    models, meta = load_models(which, external)
    models["english_fraction"] = english_fraction(source)
    (root / f"encoders_meta_{which}.json").write_text(json.dumps(meta, indent=1, default=str))
    rows = todo.to_dict("records")
    sem = threading.BoundedSemaphore(a.inflight)

    def feed():
        for r in rows:
            sem.acquire()
            yield (r, which)

    from fvmatch.extract.common import TIMER

    stats = {"items": 0, "dropped": 0, "errors": 0}
    batch: list[dict] = []
    pb = PartBuffer()
    n, t = 0, time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
        it = pool.imap_unordered(load_item, feed(), chunksize=1)
        while n < len(rows):
            try:
                item = it.next(timeout=WATCHDOG_S)
            except mp.TimeoutError as e:
                raise RuntimeError(f"no item from the workers for {WATCHDOG_S} s; aborting (a restart resumes)") from e
            batch.append(item)
            n += 1
            if len(batch) >= a.batch or n == len(rows):
                pb.add(process(batch, which, models, external))
                for _ in batch:
                    sem.release()
                batch = []
            if len(pb.uids) >= a.part or n == len(rows):
                for k, v in pb.flush(store).items():
                    stats[k] += v
                rate = n / max(time.time() - t, 1e-9)
                say(f"[{which}] {n}/{len(rows)}, {rate:.1f}/s, {stats}, gpu_s={ {k: round(v) for k, v in TIMER.t.items()} }")


def write_cache(encoder: str, index: pd.DataFrame, emb: np.ndarray, meta: dict, root: Path) -> Path:
    if len(index) != len(emb) or index.sha1.duplicated().any() or not np.isfinite(emb).all():
        raise ValueError(f"{encoder}: inconsistent cache ({len(index)} rows, {len(emb)} embeddings)")
    d = root / encoder
    d.mkdir(parents=True, exist_ok=True)
    index.reset_index(drop=True).assign(emb_row=np.arange(len(index))).to_parquet(d / "index.parquet", index=False)
    np.save(d / "emb.npy", emb.astype(np.float32 if encoder in ATTR_OUTPUTS else np.float16))
    meta = {**meta, "encoder": encoder, "dim": int(emb.shape[1]), "rows": int(len(emb)),
            "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return d


def finalize(source: str, manifest: pd.DataFrame) -> dict:
    root = paths.features(source)
    info = manifest.drop(columns=["loader", "ref", "container", "sha1", "modality"], errors="ignore")
    report: dict = {"source": source}
    dropped = set(PartStore(root, "voice").table("dropped").uid) | sampled_out(source, root)
    for which in PASSES:
        store = PartStore(root, which)
        parts = store.parts()
        if not parts:
            continue
        mfile = root / f"encoders_meta_{which}.json"
        meta = json.loads(mfile.read_text()) if mfile.exists() else {}
        items = store.table("items")
        if not len(items):
            continue
        n_part_rows = len(items)
        items["_part_row"] = np.arange(len(items))
        items = items[~items.uid.isin(dropped)].reset_index(drop=True)
        items = items.merge(info, on="uid", how="left", suffixes=("", "_m"))
        items.drop(columns="_part_row").to_parquet(root / f"items_{which}.parquet", index=False)
        keep = (~items.sha1.duplicated()).to_numpy()  # one row per content
        extra = [c for c in ("identity", "split", "lists", "gender", "video", "clip", "lang_folder", "lid", "p_bn",
                             "dur", "n_win", "aligned") if c in items]
        idx = pd.concat([items.loc[keep, ["sha1", "uid"]].rename(columns={"uid": "path"}).reset_index(drop=True),
                         items.loc[keep, extra].reset_index(drop=True)], axis=1)
        rows_in_parts = items._part_row.to_numpy()
        for n in sorted({f.name[2:-4] for p in parts for f in p.glob("e_*.npy")}):
            arr = np.concatenate([np.load(p / f"e_{n}.npy") for p in parts if (p / f"e_{n}.npy").exists()])
            if len(arr) != n_part_rows:
                raise RuntimeError(f"{source}/{n}: {len(arr)} rows vs {n_part_rows} part rows")
            write_cache(n, idx, arr[rows_in_parts[keep]], {**meta.get(n, {}), "source": source}, root)
            report[f"{n}_rows"] = int(keep.sum())
        report[f"{which}_items"] = len(items)
    for kind in ("dropped", "errors"):
        df = pd.concat([PartStore(root, w).table(kind) for w in PASSES], ignore_index=True)
        df.to_parquet(root / f"{kind}.parquet", index=False)
        report[kind] = len(df)
    (root / "extract_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--pass", dest="which", default="all", choices=["all", *PASSES, "finalize"])
    ap.add_argument("--limit", type=int, default=0, help="pilot: evenly spread sample of N items")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--part", type=int, default=512)
    ap.add_argument("--inflight", type=int, default=768)
    a = ap.parse_args(argv)
    if not (a.source in sources.ALL_SOURCES or a.source.startswith("lists_")):
        ap.error(f"unknown source {a.source}")
    if a.which == "all":
        base = [sys.executable, "-m", "fvmatch.extract.run", a.source, "--limit", str(a.limit), "--workers",
                str(a.workers), "--batch", str(a.batch), "--part", str(a.part), "--inflight", str(a.inflight)]
        for w in (*PASSES, "finalize"):
            rc = subprocess.run([*base, "--pass", w]).returncode
            if rc:
                return rc
        return 0
    manifest = sources.build(a.source)
    if a.limit:
        step = max(1, len(manifest) // a.limit)
        manifest = manifest.iloc[::step].iloc[: a.limit].reset_index(drop=True)
    root = paths.features(a.source)
    root.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(root / "manifest.parquet", index=False)
    log = open(paths.logs() / f"extract_{a.source}.log", "a")

    def say(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{a.source}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    if a.which in PASSES:
        run_pass(a.source, a.which, manifest, a, say)
    else:
        say(f"finalized: {json.dumps(finalize(a.source, manifest), default=str)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
