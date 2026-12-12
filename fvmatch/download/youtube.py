"""YouTube fetch for two annotation-only datasets (VoxCeleb1 test, VoxBlink2).

    python -m fvmatch.download.youtube vox1test  [--limit N] [--dry-run] [--workers K]
    python -m fvmatch.download.youtube voxblink2 [--limit N] [--dry-run] [--workers K]
    python -m fvmatch.download.youtube <ds> --finalize      # rewrite index.parquet only (and vox1 wav extraction)

Only official annotations are used (VoxCeleb1 test txt files of the official release, from the Hugging Face
mirror ProgramComputer/voxceleb; VoxBlink2 vb2_meta / asr_res from the VoxBlink2 authors' release). Media comes
from YouTube through yt-dlp (URL resolution only) and PyAV (HTTP range seeking, so only the needed span is
transferred). No cookies, no proxies, no bypass: a bot check or a 403 stops the run.

VoxBlink2 for this system: python -m fvmatch.download.youtube voxblink2 --segments resources/voxblink2_rows.parquet
fetches the training segments listed there (videos that are no longer online are recorded and skipped).

Layout (root = <data root>/raw/youtube):
    vox1test/<spk>/<ytid>/<utt>.jpg   224x224 loose square crop of the middle frame
    vox1test/<spk>/<ytid>/<utt>.wav   copied from the official wav zip
    voxblink2/<lang>/<spk>/<ytid>_<start>.{wav,jpg}
    <ds>/index.jsonl (append-only status log)  and  <ds>/index.parquet (latest row per utt_id)

Face crops
    vox1test: the annotation gives a face box per frame (X Y W H, 25 fps frame numbers) in a frame that is
      360 px high (verified against SCRFD detections); boxes are scaled by frame_height/360. The crop is
      a square of 2.0 x max(W, H) centred on the box of the middle frame, resized to 224x224.
    voxblink2: vb2_meta carries per-frame face boxes (7 header lines + `frame x y w h`, pixels of the <=720p
      download), so the same 2.0x loose square crop is used. If the box does not fit the fetched frame the
      middle frame is saved whole with the short side resized to 224 (note='full_frame'); SCRFD
      downstream then finds the face. Language = majority Whisper label of the speaker (official asr_res).

Ethics: no identity lookup of any kind. Channel/uploader names in VoxBlink2 spk_info are never read.
Bengali is excluded by language label and no Bengali audio is kept.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import shutil
import threading
import time
import wave
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fvmatch import paths

FACE_SIZE = 224
FPS_VOX1 = 25.0
CROP_MARGIN = 2.0
SR = 16000
BANNED_LANGS = {"bn", "ben", "bengali", "bangla", "bn-bd", "bn-in"}
MAX_ATTEMPTS = 3  # transient failures are retried on later runs at most this many times

# failure reasons that will never change (video gone), so never retry
PERMANENT = {"unavailable", "private", "removed", "copyright", "age", "geo", "members", "no_format", "empty_span"}


class StopRun(RuntimeError):
    """Bot check / repeated 429 / 403: stop everything instead of trying to get around it."""


def root(ds: str) -> Path:
    return paths.raw() / "youtube" / ds


def _log(ds: str) -> logging.Logger:
    lg = logging.getLogger(f"fvmatch.youtube.{ds}")
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fh = logging.FileHandler(paths.logs() / f"youtube_{ds}.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(message)s"))
        lg.addHandler(sh)
    return lg


# ---------------------------------------------------------------------------------------------
# VoxCeleb1 annotations
# ---------------------------------------------------------------------------------------------
@dataclass
class Vox1Utt:
    speaker: str
    ytid: str
    utt: str  # e.g. "00022"
    frames: list  # [(frame, x, y, w, h)]

    @property
    def uid(self) -> str:
        return f"{self.speaker}/{self.ytid}/{self.utt}"

    @property
    def span(self) -> tuple[float, float]:
        return self.frames[0][0] / FPS_VOX1, (self.frames[-1][0] + 1) / FPS_VOX1

    def middle(self) -> tuple[float, tuple]:
        """(time in s, (x, y, w, h)) of the middle frame of the span."""
        f, x, y, w, h = self.frames[len(self.frames) // 2]
        return (f + 0.5) / FPS_VOX1, (x, y, w, h)


def parse_vox1_txt(text: str, utt: str) -> Vox1Utt:
    ident = ref = None
    frames = []
    in_table = False
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("Identity"):
            ident = s.split(":", 1)[1].strip()
        elif s.startswith("Reference"):
            ref = s.split(":", 1)[1].strip()
        elif s.startswith("FRAME"):
            in_table = True
        elif in_table:
            p = s.split()
            if len(p) == 5:
                frames.append(tuple(int(v) for v in p))
    if not ident or not ref or not frames:
        raise ValueError(f"unparseable vox1 annotation {utt}")
    return Vox1Utt(ident, ref, utt, frames)


def load_vox1_annotations(zpath: Path | None = None) -> list[Vox1Utt]:
    zpath = zpath or paths.raw() / "vox1" / "vox1_test_txt.zip"
    if not zpath.exists():
        import urllib.request

        zpath.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/ProgramComputer/voxceleb/resolve/main/vox1/vox1_test_txt.zip", zpath)
    out = []
    with zipfile.ZipFile(zpath) as z:
        for n in sorted(z.namelist()):
            if n.endswith(".txt"):
                out.append(parse_vox1_txt(z.read(n).decode("utf-8", "replace"), Path(n).stem))
    return out


def round_robin(groups: dict[str, list], per_turn: int = 1) -> list:
    """Interleave lists: turn 1 takes `per_turn` items from every group (in sorted key order),
    turn 2 the next `per_turn`, and so on. A prefix of the result is as balanced as possible."""
    keys = sorted(groups)
    pos = {k: 0 for k in keys}
    out = []
    while True:
        took = False
        for k in keys:
            chunk = groups[k][pos[k]:pos[k] + per_turn]
            if chunk:
                out.extend(chunk)
                pos[k] += len(chunk)
                took = True
        if not took:
            return out


def select_vox1(utts: list[Vox1Utt], limit: int | None) -> list[Vox1Utt]:
    """Round-robin over speakers, then over the speaker's videos (one utt per video first)."""
    per_spk: dict[str, list] = {}
    by_spk_vid: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for u in utts:
        by_spk_vid[u.speaker][u.ytid].append(u)
    for spk, vids in by_spk_vid.items():
        per_spk[spk] = round_robin({v: sorted(us, key=lambda u: u.utt) for v, us in vids.items()})
    order = round_robin(per_spk)
    return order[:limit] if limit else order


def square_crop_box(box, img_w: int, img_h: int, margin: float = CROP_MARGIN):
    """Square window (x0, y0, x1, y1) of side margin*max(w,h) centred on the box, kept inside the image."""
    x, y, w, h = box
    side = min(margin * max(w, h), img_w, img_h)
    side = max(side, 8.0)
    cx, cy = x + w / 2.0, y + h / 2.0
    x0 = min(max(cx - side / 2, 0), img_w - side)
    y0 = min(max(cy - side / 2, 0), img_h - side)
    return int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))


REF_HEIGHT = 360  # VoxCeleb1 boxes are in a 360-pixel-high frame (measured with SCRFD: 1280x720 -> x0.5, 600x480 -> x0.75)


def scale_box(box, img_h: int):
    """Annotation pixels -> pixels of the fetched stream. Returns (box, scale)."""
    s = img_h / REF_HEIGHT
    return tuple(v * s for v in box), s


# ---------------------------------------------------------------------------------------------
# Index (append-only jsonl, latest record per utt_id wins)
# ---------------------------------------------------------------------------------------------
def _is_network_row(r: dict) -> bool:
    return r.get("reason") == "network" or is_network_error(r.get("note") or "")


class Index:
    def __init__(self, ds: str):
        self.ds = ds
        self.dir = root(ds)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "index.jsonl"
        self.lock = threading.Lock()
        self.rows: dict[str, dict] = {}
        self.attempts: dict[str, int] = defaultdict(int)
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[r["utt_id"]] = r
                    if r["status"] != "ok" and not _is_network_row(r):
                        self.attempts[r["utt_id"]] += 1

    def done(self, uid: str) -> bool:
        r = self.rows.get(uid)
        if r is None:
            return False
        if r["status"] == "ok" or r.get("reason") in PERMANENT:
            return True
        return self.attempts[uid] >= MAX_ATTEMPTS

    def add(self, row: dict):
        with self.lock:
            self.rows[row["utt_id"]] = row
            if row["status"] != "ok" and not _is_network_row(row):
                self.attempts[row["utt_id"]] += 1
            with open(self.path, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    def to_parquet(self) -> pd.DataFrame:
        df = pd.DataFrame(list(self.rows.values()))
        if len(df):
            df.to_parquet(self.dir / "index.parquet", index=False)
        return df


# ---------------------------------------------------------------------------------------------
# yt-dlp / PyAV plumbing
# ---------------------------------------------------------------------------------------------
_FAIL_PATTERNS = [
    (r"private video", "private"),
    (r"video unavailable|this video is unavailable|this video is not available|no longer available|does not exist", "unavailable"),
    (r"removed|terminated|violat", "removed"),
    (r"copyright", "copyright"),
    (r"confirm your age|age-restricted|inappropriate", "age"),
    (r"not available in your country|blocked it in your country|geo", "geo"),
    (r"members-only|join this channel", "members"),
    (r"requested format is not available|no video formats", "no_format"),
]


NETWORK_PATTERNS = r"failed to resolve|unable to download api page|name resolution|network is unreachable|timed out|connection (reset|refused|aborted)|remote end closed"


def is_network_error(msg: str) -> bool:
    return bool(re.search(NETWORK_PATTERNS, str(msg).lower()))


def classify_error(msg: str) -> str:
    """Per-video failures (private, age-gated, removed, a single 403 ...) are recorded and skipped.
    Only a session-wide bot check stops the run (rerun later to resume); it is never
    worked around."""
    m = msg.lower()
    if is_network_error(m):  # our connection, not the video: retry later, never a video failure
        return "network"
    for pat, name in _FAIL_PATTERNS:  # per-video reasons first, so an age gate is not a bot check
        if re.search(pat, m):
            return name
    if "not a bot" in m:
        raise StopRun(f"bot check from YouTube: {msg[:300]}")
    if "please sign in" in m or "sign in to confirm" in m:
        # one login-only video is skipped; only a streak across different videos means a session block
        return "login_required"
    if "429" in m or "too many requests" in m:
        return "rate_limited"
    if "http error 403" in m:
        return "forbidden"
    return "error"


LOGIN_STREAK_STOP = 5  # consecutive different videos demanding sign-in -> treat as a session-wide block


class Resolver:
    """yt-dlp URL resolution with polite sleeps and 429 backoff."""

    def __init__(self, want_audio: bool, height: int = 720, sleep=(1.0, 2.5), log=None):
        self.want_audio = want_audio
        self.height = height
        self.sleep = sleep
        self.log = log
        self._last = 0.0
        self._lock = threading.Lock()
        self._strikes = 0

    def _polite(self):
        with self._lock:
            wait = self._last + random.uniform(*self.sleep) - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def resolve(self, ytid: str) -> dict:
        """-> {'video': (url, headers) | None, 'audio': (url, headers) | None, 'duration': s}
        Raises VideoFail(reason, msg)."""
        import yt_dlp

        v = f"bv*[height<={self.height}][protocol=https]/bv*[height<={self.height}]/bv*"
        fmt = f"({v})+(ba[protocol=https]/ba)" if self.want_audio else v
        opts = {"quiet": True, "no_warnings": True, "format": fmt, "skip_download": True,
                "socket_timeout": 25, "noplaylist": True}
        for attempt in range(3):
            self._polite()
            try:
                with yt_dlp.YoutubeDL(opts) as y:
                    info = y.extract_info(f"https://www.youtube.com/watch?v={ytid}", download=False)
                self._strikes = 0
                self._login_streak = 0
                self._net_streak = 0
                break
            except Exception as e:  # yt_dlp.utils.DownloadError and network errors
                reason = classify_error(str(e))
                if reason == "rate_limited":
                    self._strikes += 1
                    if self._strikes >= 3:
                        raise StopRun("repeated HTTP 429 from YouTube") from e
                    back = 60 * 2 ** attempt
                    if self.log:
                        self.log.info(f"429, backing off {back}s")
                    time.sleep(back)
                    continue
                if reason == "network":
                    self._net_streak = getattr(self, "_net_streak", 0) + 1
                    if self._net_streak >= 3:
                        raise StopRun("network unreachable (3 consecutive errors)") from e
                    time.sleep(30 * self._net_streak)
                    continue
                if reason == "login_required":
                    self._login_streak = getattr(self, "_login_streak", 0) + 1
                    if self._login_streak >= LOGIN_STREAK_STOP:
                        raise StopRun(f"{self._login_streak} videos in a row demand sign-in (session block)") from e
                raise VideoFail(reason, str(e).replace("\n", " ")[:300]) from e
        else:
            raise VideoFail("rate_limited", "429 after backoff")
        fmts = info.get("requested_formats") or [info]
        out = {"video": None, "audio": None, "duration": info.get("duration") or 0}
        for f in fmts:
            h = ({"User-Agent": "", **(f.get("http_headers") or {})})
            if f.get("vcodec", "none") != "none":
                out["video"] = (f["url"], h)
            elif f.get("acodec", "none") != "none":
                out["audio"] = (f["url"], h)
        if out["video"] is None:
            raise VideoFail("no_format", "no video format")
        hs = [f.get("height") for f in (info.get("formats") or []) if f.get("vcodec", "none") != "none"
              and f.get("height") and f["height"] <= 720]
        out["ref_h"] = max(hs) if hs else 720  # height of the stream the VoxBlink2 authors annotated (bv<=720p)
        return out


class VideoFail(Exception):
    def __init__(self, reason: str, msg: str = ""):
        super().__init__(f"{reason}: {msg}")
        self.reason, self.msg = reason, msg


def _open(url_headers):
    import av

    url, headers = url_headers
    hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items() if v)
    return av.open(url, options={"headers": hdr}, timeout=30.0)


_forbidden = {"n": 0}


def open_stream(res, ytid):
    """resolve + open the video stream. An HTTP 403 on the stream is recorded as 'forbidden' and is NOT
    worked around (no other client/format tricks); 5 consecutive 403s stop the whole run."""
    info = res.resolve(ytid)
    try:
        c = _open(info["video"])
    except Exception as e:
        if "403" in str(e):
            _forbidden["n"] += 1
            if _forbidden["n"] >= 5:
                raise StopRun("5 consecutive HTTP 403 from googlevideo") from e
            raise VideoFail("forbidden", "HTTP 403 on stream") from e
        raise
    _forbidden["n"] = 0
    return info, c


def grab_frame(container, t: float):
    """First decoded video frame at time >= t (after seeking to the previous keyframe) as PIL RGB."""
    stream = container.streams.video[0]
    container.seek(int(max(t, 0) * 1_000_000))
    last = None
    for fr in container.decode(stream):
        last = fr
        if fr.time is not None and fr.time >= t - 0.5 / 25:
            break
    if last is None:
        raise VideoFail("decode", "no frame")
    return last.to_image().convert("RGB")


def grab_audio(container, t0: float, t1: float) -> np.ndarray:
    """16 kHz mono float32 samples of [t0, t1]."""
    import av

    stream = container.streams.audio[0]
    container.seek(int(max(t0, 0) * 1_000_000))
    rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks, start_t = [], None
    for fr in container.decode(stream):
        if fr.time is None:
            continue
        if fr.time + (fr.samples / fr.sample_rate) < t0:
            continue
        if fr.time > t1:
            break
        if start_t is None:
            start_t = fr.time
        for o in rs.resample(fr):
            chunks.append(o.to_ndarray().reshape(-1))
    if not chunks:
        raise VideoFail("decode", "no audio")
    y = np.concatenate(chunks).astype(np.float32) / 32768.0
    skip = max(0, int(round((t0 - start_t) * SR)))
    y = y[skip:skip + int(round((t1 - t0) * SR))]
    if len(y) < SR:  # under 1 s: the seek/decode missed the span
        raise VideoFail("decode", f"only {len(y) / SR:.2f}s audio")
    return y


def write_wav(path: Path, y: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(y * 32768.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def save_jpg(im, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.jpg")
    im.save(tmp, quality=95)
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------
def vox1_face_path(u: Vox1Utt) -> Path:
    return root("vox1test") / u.speaker / u.ytid / f"{u.utt}.jpg"


def vox1_voice_path(u: Vox1Utt) -> Path:
    return root("vox1test") / u.speaker / u.ytid / f"{u.utt}.wav"


def vb2_stem(lang: str, spk: str, ytid: str, start: float) -> Path:
    return root("voxblink2") / lang / spk / f"{ytid}_{start:g}"


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------------------------
# vox1test job
# ---------------------------------------------------------------------------------------------
def _vox1_row(u, status, reason="", face="", voice="", secs=0.0, note=""):
    s, e = u.span
    return {"utt_id": u.uid, "speaker": u.speaker, "language": "", "ytid": u.ytid, "start": round(s, 3),
            "end": round(e, 3), "face_path": face, "voice_path": voice, "status": status, "reason": reason,
            "secs": round(secs, 2), "note": note, "ts": _now()}


def run_vox1(limit, dry_run, workers=1, log=None):
    log = log or _log("vox1test")
    utts = select_vox1(load_vox1_annotations(), limit)
    idx = Index("vox1test")
    todo = [u for u in utts if not idx.done(u.uid)]
    global MORE_LEFT
    if max_new is not None and len(todo) > max_new:  # short rounds (exit code 4: more remain)
        todo, MORE_LEFT = todo[:max_new], True
    by_vid: dict[str, list] = {}
    for u in todo:  # keep the round-robin order of first appearance of each video
        by_vid.setdefault(u.ytid, []).append(u)
    log.info(f"vox1test: selected {len(utts)}, todo {len(todo)} in {len(by_vid)} videos")
    if dry_run:
        for vid, us in list(by_vid.items())[:5]:
            log.info(f"  would fetch {vid}: {len(us)} utts, e.g. {us[0].uid} -> {vox1_face_path(us[0])}")
        return idx.to_parquet()
    res = Resolver(want_audio=False, height=720, log=log)
    stop = threading.Event()

    def job(item):
        vid, us = item
        if stop.is_set():
            return
        t0 = time.time()
        try:
            info, c = open_stream(res, vid)
        except VideoFail as e:
            for u in us:
                idx.add(_vox1_row(u, "fail", e.reason, note=e.msg))
            log.info(f"FAIL video {vid} ({len(us)} utts): {e}")
            return
        except StopRun as e:
            log.info(f"STOP: {e}")
            stop.set()
            return
        except Exception as e:
            for u in us:
                idx.add(_vox1_row(u, "fail", "open_error", note=str(e)[:200]))
            log.info(f"FAIL video {vid} open: {e}")
            return
        try:
            for u in sorted(us, key=lambda u: u.span[0]):
                t1 = time.time()
                try:
                    t, box = u.middle()
                    im = grab_frame(c, t)
                    box, sc = scale_box(box, im.height)
                    im = im.crop(square_crop_box(box, im.width, im.height)).resize((FACE_SIZE, FACE_SIZE))
                    fp = vox1_face_path(u)
                    save_jpg(im, fp)
                    idx.add(_vox1_row(u, "ok", face=str(fp), secs=time.time() - t1,
                                      note=f"box_scale={sc:.3f}"))
                except Exception as e:
                    idx.add(_vox1_row(u, "fail", getattr(e, "reason", "decode"), note=str(e)[:200]))
            log.info(f"video {vid}: {len(us)} utts in {time.time() - t0:.1f}s")
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
        list(ex.map(job, by_vid.items()))
    extract_vox1_wavs(idx, log)
    df = idx.to_parquet()
    _summary(df, log)
    global STOPPED
    STOPPED = STOPPED or stop.is_set()
    return df


def extract_vox1_wavs(idx: Index, log=None, zpath: Path | None = None):
    """Copy official wavs of every ok utterance next to its jpg (skipped while the zip is incomplete)."""
    zpath = zpath or paths.raw() / "vox1" / "vox1_test_wav.zip"
    if not (zpath.exists() and zpath.with_name(zpath.name + ".ok").exists()):
        if log:
            log.info("official wav zip not complete; voice rows omitted for now")
        return
    n = 0
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for uid, r in list(idx.rows.items()):
            if r["status"] != "ok":
                continue
            member = f"wav/{uid}.wav"
            dst = Path(r["face_path"]).with_suffix(".wav")
            if member in names and not dst.exists():
                with z.open(member) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)
                n += 1
            if dst.exists() and not r.get("voice_path"):
                r["voice_path"] = str(dst)
                idx.add(r)
    if log:
        log.info(f"extracted {n} official wavs")


# ---------------------------------------------------------------------------------------------
# VoxBlink2
# ---------------------------------------------------------------------------------------------
@dataclass
class Vb2Utt:
    speaker: str
    language: str
    ytid: str
    start: float
    end: float
    box: tuple | None = None  # (x, y, w, h) of the middle frame, pixels of the downloaded (<=720p) video

    @property
    def uid(self) -> str:
        return f"{self.language}/{self.speaker}/{self.ytid}_{self.start:g}"


def select_diverse(cands: list[Vb2Utt], n_english: int = 5000, per_turn: int = 2,
                   limit: int | None = None, seed: int = 0, max_per_speaker: int | None = None) -> list[Vb2Utt]:
    """Round-robin over languages, then over that language's speakers (`per_turn` utterances of a speaker
    per visit, taken from different videos first). English stops after `n_english` utterances; every
    other language is unbounded. Bengali is dropped. A prefix of the result is maximally diverse.
    `max_per_speaker` caps utterances per speaker (identity breadth first)."""
    rng = random.Random(seed)
    tree: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for u in cands:
        if u.language.lower() in BANNED_LANGS:
            continue
        tree[u.language][u.speaker].append(u)
    lang_lists: dict[str, list] = {}
    for lang, spks in tree.items():
        per_spk = {}
        for spk, us in spks.items():
            by_vid = defaultdict(list)
            for u in sorted(us, key=lambda u: (u.ytid, u.start)):
                by_vid[u.ytid].append(u)
            per_spk[spk] = round_robin(by_vid)[:max_per_speaker]
        keys = sorted(per_spk)
        rng.shuffle(keys)  # speaker visiting order is a seeded shuffle, not alphabetical
        ordered = []
        pos = {k: 0 for k in keys}
        while True:
            took = False
            for k in keys:
                chunk = per_spk[k][pos[k]:pos[k] + per_turn]
                if chunk:
                    ordered.append(chunk)  # one visit = one chunk
                    pos[k] += len(chunk)
                    took = True
            if not took:
                break
        lang_lists[lang] = ordered
    # interleave languages visit by visit
    out: list[Vb2Utt] = []
    n_en = 0
    langs = sorted(lang_lists)
    ptr = {k: 0 for k in langs}
    while True:
        took = False
        for lang in langs:
            i = ptr[lang]
            if i >= len(lang_lists[lang]):
                continue
            ptr[lang] += 1
            chunk = lang_lists[lang][i]
            if lang.lower() in ("english", "en", "eng"):
                chunk = chunk[:max(0, n_english - n_en)]
                n_en += len(chunk)
            if chunk:
                out.extend(chunk)
                took = True
        if not took:
            break
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


META_DIR = paths.raw() / "youtube" / "_meta"
VB2_FPS = 25.0  # the official downloader re-encodes to 25 fps, meta frame numbers refer to that
VB2_MAX_PER_SPEAKER = 10
VB2_ENGLISH_SPEAKERS = 0  # VoxBlink2 contributes no English (neither speakers nor utterances)


def parse_vb2_meta(text: str):
    """VoxBlink2 meta/<spk>/<ytid>/<utt>.txt (verified on the real file): 7 header lines (Identity, Reference,
    `Start and Duration:<TAB>s<TAB>d`, KBPS, blank, `FRAME X Y W H`, blank) then `frame x y w h` rows, frame =
    zero-padded index at 25 fps of the downloaded video (first 60 s, <=720p). Like the official cropper:
    start = first_frame/25, end = last_frame/25 (the header Start is NOT used, it can differ from the first
    frame). Box pixels are those of the downloaded video at its native height, not 360-high.
    Returns (start_s, end_s, middle box)."""
    rows = []
    for line in text.splitlines()[7:]:
        p = line.split()
        if len(p) == 5 and all(re.fullmatch(r"-?\d+", v) for v in p):
            rows.append(tuple(int(v) for v in p))
    if not rows:
        raise ValueError("no frame rows")
    f, x, y, w, h = rows[len(rows) // 2]
    return rows[0][0] / VB2_FPS, rows[-1][0] / VB2_FPS, (x, y, w, h)


def speaker_languages(meta_dir: Path) -> pd.Series:
    """Speaker -> majority Whisper language code (official asr_res annotation, one label per utterance)."""
    lang_p = meta_dir / "vb2_lang.parquet"
    if not lang_p.exists():
        import tarfile

        rows = []
        with tarfile.open(meta_dir / "asr_res.tar.gz", "r|gz") as tf:
            for m in tf:
                if m.isfile():
                    for line in tf.extractfile(m).read().decode("utf-8", "replace").splitlines():
                        p = line.split("\t", 3)
                        if len(p) >= 3:
                            spk, rest = p[0].split("-", 1)
                            ytid, utt = rest.rsplit("-", 1)
                            rows.append((spk, ytid, utt, p[1], len(p[2])))
        pd.DataFrame(rows, columns=["speaker", "ytid", "utt", "lang", "nchar"]).to_parquet(lang_p, index=False)
    df = pd.read_parquet(lang_p)
    return df.groupby("speaker").lang.agg(lambda x: x.value_counts().index[0])


def build_candidates(meta_dir: Path | None = None, seed: int = 0, log=None) -> Path:
    """Join vb2_meta.tar.gz (timestamps, face boxes) with the Whisper language of asr_res. Keeps at most
    VB2_MAX_PER_SPEAKER utterances per speaker and VB2_ENGLISH_SPEAKERS English speakers (0 = none);
    Bengali speakers/utterances are dropped here already. The meta tar is streamed in one pass."""
    import tarfile

    log = log or _log("voxblink2")
    meta_dir = meta_dir or META_DIR
    lang = speaker_languages(meta_dir)
    utt_lang = pd.read_parquet(meta_dir / "vb2_lang.parquet").set_index(["speaker", "ytid", "utt"]).lang
    rng = random.Random(seed)
    en = sorted(lang.index[lang == "en"])
    rng.shuffle(en)
    keep_en = set(en[:VB2_ENGLISH_SPEAKERS])
    rows, per_spk = [], defaultdict(int)
    with tarfile.open(meta_dir / "vb2_meta.tar.gz", "r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".txt"):
                continue
            parts = Path(m.name).parts  # meta/<spk>/<ytid>/<utt>.txt
            spk, ytid, utt = parts[-3], parts[-2], Path(parts[-1]).stem
            sl = lang.get(spk)
            if sl is None or sl.lower() in BANNED_LANGS or (sl == "en" and spk not in keep_en):
                continue
            if per_spk[spk] >= VB2_MAX_PER_SPEAKER:
                continue
            ul = str(utt_lang.get((spk, ytid, utt), sl)).lower()
            if ul in BANNED_LANGS or (ul == "en" and not VB2_ENGLISH_SPEAKERS):
                continue
            try:
                st, en_, box = parse_vb2_meta(tf.extractfile(m).read().decode("utf-8", "replace"))
            except ValueError:
                continue
            per_spk[spk] += 1
            rows.append((spk, sl, ytid, st, en_, *box))
    df = pd.DataFrame(rows, columns=["speaker", "language", "ytid", "start", "end", "bx", "by", "bw", "bh"])
    out = meta_dir / "vb2_candidates.parquet"
    df.to_parquet(out, index=False)
    log.info(f"candidates: {len(df)} utts, {df.speaker.nunique()} speakers, {df.language.nunique()} languages")
    return out


def load_vb2_candidates(meta_dir: Path | None = None) -> list[Vb2Utt]:
    meta_dir = meta_dir or META_DIR
    cache = meta_dir / "vb2_candidates.parquet"
    if not cache.exists():
        raise SystemExit(
            f"{cache} missing: needs the official vb2_meta.tar.gz (Google Drive, currently quota-blocked) and "
            "asr_res.tar.gz in _meta/, then `python -m fvmatch.download.youtube voxblink2 --build-candidates`")
    df = pd.read_parquet(cache)
    return [Vb2Utt(r.speaker, r.language, r.ytid, float(r.start), float(r.end), (r.bx, r.by, r.bw, r.bh))
            for r in df.itertuples()]


def _vb2_row(u, status, reason="", face="", voice="", secs=0.0, note=""):
    return {"utt_id": u.uid, "speaker": u.speaker, "language": u.language, "ytid": u.ytid, "start": u.start,
            "end": u.end, "face_path": face, "voice_path": voice, "status": status, "reason": reason,
            "secs": round(secs, 2), "note": note, "ts": _now()}


def vb2_face(im, box, ref_h: int = 720):
    """Loose 224 crop around the official box (pixels of the ref_h-high annotated stream, scaled to the
    fetched stream) when it fits the frame; otherwise the whole frame with the short side resized to 224
    (SCRFD downstream finds the face). Returns (image, note)."""
    if box is not None:
        s = im.height / ref_h
        box = tuple(v * s for v in box)
        x, y, w, h = box
        if w > 8 and h > 8 and x >= 0 and y >= 0 and x + w <= im.width and y + h <= im.height:
            return im.crop(square_crop_box(box, im.width, im.height)).resize((FACE_SIZE, FACE_SIZE)), ""
    return full_frame_224(im), "full_frame"


def full_frame_224(im):
    """Whole frame, short side resized to 224 (no detector here; SCRFD downstream finds the face)."""
    w, h = im.size
    s = FACE_SIZE / min(w, h)
    return im.resize((max(FACE_SIZE, round(w * s)), max(FACE_SIZE, round(h * s))))


def run_vb2(limit, dry_run, workers=1, log=None, n_english=0, max_new=None, max_per_speaker=None, first_langs=None,
            first_breadth=None, segments=None):
    log = log or _log("voxblink2")
    cands = load_vb2_candidates()
    if segments:  # only the listed utterances (e.g. resources/voxblink2_rows.parquet: the system's training rows)
        want = set(pd.read_parquet(segments).uid.str.split(":", n=1).str[1])
        cands = [u for u in cands if u.uid in want]
        log.info(f"--segments: {len(cands)} of {len(want)} listed utterances are candidates")
    if first_langs:  # these language folders first (e.g. South Asian languages)
        first = {x.lower() for x in first_langs}
        fc = [u for u in cands if u.language.lower() in first]
        utts = select_diverse(fc, n_english=n_english, max_per_speaker=max_per_speaker)
        if first_breadth:  # every speaker of those languages gets this many utterances first
            head = select_diverse(fc, n_english=n_english, max_per_speaker=first_breadth)
            seen = {u.uid for u in head}
            utts = [*head, *(u for u in utts if u.uid not in seen)]
        utts = [*utts, *select_diverse([u for u in cands if u.language.lower() not in first], n_english=n_english,
                                       max_per_speaker=max_per_speaker)][:limit]
    else:
        utts = select_diverse(cands, n_english=n_english, limit=limit, max_per_speaker=max_per_speaker)
    idx = Index("voxblink2")
    todo = [u for u in utts if not idx.done(u.uid)]
    global MORE_LEFT
    if max_new is not None and len(todo) > max_new:  # short rounds (exit code 4: more remain)
        todo, MORE_LEFT = todo[:max_new], True
    by_vid: dict[str, list] = {}
    for u in todo:
        by_vid.setdefault(u.ytid, []).append(u)
    langs = pd.Series([u.language for u in utts]).value_counts().to_dict()
    log.info(f"voxblink2: selected {len(utts)} ({len(langs)} langs {dict(list(langs.items())[:8])}), "
             f"todo {len(todo)} in {len(by_vid)} videos")
    if dry_run:
        for u in utts[:8]:
            log.info(f"  {u.uid} [{u.start:g}-{u.end:g}s]")
        return idx.to_parquet()
    res = Resolver(want_audio=True, height=480, log=log)
    stop = threading.Event()

    def job(item):
        vid, us = item
        if stop.is_set():
            return
        t0 = time.time()
        try:
            info, cv = open_stream(res, vid)
            ca = _open(info["audio"]) if info["audio"] else None
        except VideoFail as e:
            for u in us:
                idx.add(_vb2_row(u, "fail", e.reason, note=e.msg))
            log.info(f"FAIL video {vid} ({len(us)} utts): {e}")
            return
        except StopRun as e:
            log.info(f"STOP: {e}")
            stop.set()
            return
        except Exception as e:
            for u in us:
                idx.add(_vb2_row(u, "fail", "open_error", note=str(e)[:200]))
            log.info(f"FAIL video {vid} open: {e}")
            return
        try:
            for u in us:
                t1 = time.time()
                try:
                    if u.end - u.start < 1.0:
                        raise VideoFail("empty_span", "shorter than 1 s")
                    if ca is None:
                        raise VideoFail("no_format", "no audio stream")
                    y = grab_audio(ca, u.start, u.end)
                    im, note = vb2_face(grab_frame(cv, (u.start + u.end) / 2), u.box, info.get("ref_h", 720))
                    stem = vb2_stem(u.language, u.speaker, u.ytid, u.start)
                    # append, not with_suffix: "<ytid>_16.36" + with_suffix would give "<ytid>_16.wav"
                    wav, jpg = stem.parent / f"{stem.name}.wav", stem.parent / f"{stem.name}.jpg"
                    write_wav(wav, y)
                    save_jpg(im, jpg)
                    idx.add(_vb2_row(u, "ok", face=str(jpg), voice=str(wav), secs=time.time() - t1, note=note))
                except Exception as e:
                    idx.add(_vb2_row(u, "fail", getattr(e, "reason", "decode"), note=str(e)[:200]))
            log.info(f"video {vid}: {len(us)} utts in {time.time() - t0:.1f}s")
        finally:
            cv.close()
            if ca is not None:
                ca.close()

    with ThreadPoolExecutor(max_workers=min(workers, 3)) as ex:
        list(ex.map(job, by_vid.items()))
    df = idx.to_parquet()
    _summary(df, log)
    global STOPPED
    STOPPED = STOPPED or stop.is_set()
    return df


STOPPED = False  # set when a run ended on a bot check / repeated 429 / 403 streak
MORE_LEFT = False  # set when --max-new cut the round short and candidates remain


# ---------------------------------------------------------------------------------------------
# Manifest for fvmatch.extract.sources
# ---------------------------------------------------------------------------------------------
def manifest(ds: str) -> pd.DataFrame:
    """One face row and one voice row per ok utterance, in the fvmatch.extract.sources format."""
    from fvmatch.extract.sources import _frame

    p = root(ds) / "index.parquet"
    if not p.exists():
        return _frame([])
    df = pd.read_parquet(p)
    df = df[df.status == "ok"]
    rows = []
    for r in df.itertuples():
        base = {"loader": "file", "container": "", "sha1": "", "external": True,
                "identity": f"{ds}_{r.speaker}", "lang_folder": r.language or "", "video": r.ytid}
        rows.append({"uid": f"face:{r.utt_id}", "modality": "face", "ref": str(Path(r.face_path).resolve()), **base})
        if r.voice_path and Path(r.voice_path).exists():
            rows.append({"uid": f"voice:{r.utt_id}", "modality": "voice",
                         "ref": str(Path(r.voice_path).resolve()), **base})
    return _frame(rows)


def _summary(df: pd.DataFrame, log):
    if not len(df):
        return
    ok = (df.status == "ok").sum()
    log.info(f"index: {len(df)} rows, ok {ok} ({100 * ok / len(df):.0f}%), reasons "
             f"{df[df.status != 'ok'].reason.value_counts().to_dict()}")
    if ok:
        log.info(f"median secs per ok utt {df[df.status == 'ok'].secs.median():.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fvmatch.download.youtube")
    ap.add_argument("ds", choices=["vox1test", "voxblink2"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="concurrent videos (max 3)")
    ap.add_argument("--max-new", type=int, default=None, help="voxblink2: fetch at most N not-yet-done utterances, then exit 4 if more remain")
    ap.add_argument("--english", type=int, default=0, help="voxblink2: English utterance cap (0 = no English)")
    ap.add_argument("--max-per-speaker", type=int, default=None, help="voxblink2: utterances per speaker cap")
    ap.add_argument("--first-langs", default="", help="voxblink2: comma list of language folders fetched first")
    ap.add_argument("--first-breadth", type=int, default=None,
                    help="voxblink2: every --first-langs speaker gets this many utterances before any gets more")
    ap.add_argument("--segments", default=None, help="voxblink2: parquet with a uid column; fetch only those utterances")
    ap.add_argument("--finalize", action="store_true", help="only rewrite index.parquet / extract vox1 wavs")
    ap.add_argument("--build-candidates", action="store_true", help="voxblink2: build candidate table from _meta")
    a = ap.parse_args(argv)
    if a.build_candidates:
        build_candidates()
        return
    if a.finalize:
        idx = Index(a.ds)
        if a.ds == "vox1test":
            extract_vox1_wavs(idx, _log(a.ds))
        _summary(idx.to_parquet(), _log(a.ds))
        return
    if a.ds == "vox1test":
        run_vox1(a.limit, a.dry_run, a.workers)
    else:
        run_vb2(a.limit, a.dry_run, a.workers, n_english=a.english, max_new=a.max_new, max_per_speaker=a.max_per_speaker,
                first_langs=[x for x in a.first_langs.split(",") if x] or None, first_breadth=a.first_breadth,
                segments=a.segments)
    if STOPPED:
        return 3  # stopped by YouTube or the network: back off, then resume
    return 4 if MORE_LEFT else 0  # 4: batch done, more candidates remain; 0: all processed


if __name__ == "__main__":
    sys.exit(main())
