"""Per-item CPU work, run in worker processes: decoding, image resizing, voice activity detection, segmenting and
filterbank features.

Images: PIL RGB. Audio: 16 kHz mono float32. mp4 (VoxCeleb2): decoded with PyAV from the zip member bytes; the face
is the middle video frame, the voice the whole audio track resampled to 16 kHz mono.

Canonical voice segments: Silero VAD keeps the speech regions (the full clip if under 1 s of speech remains).
Clips of 6 s or less are one segment, centre-trimmed to a multiple of 0.1 s (at most 0.1 s removed, so that segments
of different clips batch without padding); longer clips are cut into 3 s windows with a 1.5 s hop. Speaker encoders
embed every segment; the clip embedding is L2(mean of the L2-normalised segment embeddings).
"""

from __future__ import annotations

import io

import numpy as np

SR = 16000
QUANTUM = 1600  # 0.1 s
MIN_SPEECH_S, WHOLE_MAX_S, WIN_S, HOP_S = 1.0, 6.0, 3.0, 1.5
_VAD = None


# ------------------------------------------------------------------------------------------------ loading
def load_image_bytes(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_audio_bytes(data: bytes) -> np.ndarray:
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio

        y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
    return np.ascontiguousarray(y, dtype=np.float32)


def decode_mp4(data: bytes, want_face: bool = True, want_voice: bool = True) -> dict:
    """{'rgb': middle frame (H, W, 3) uint8, 'n_frames'} and/or {'wav': 16 kHz mono float32, 'dur'}."""
    import av

    out: dict = {}
    if want_face:
        with av.open(io.BytesIO(data)) as c:
            frames = list(c.decode(c.streams.video[0]))
            if not frames:
                raise ValueError("no video frames")
            out["n_frames"] = len(frames)
            out["rgb"] = frames[len(frames) // 2].to_ndarray(format="rgb24")
    if want_voice:
        with av.open(io.BytesIO(data)) as c:
            if not c.streams.audio:
                raise ValueError("no audio stream")
            rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
            chunks = []
            for fr in c.decode(c.streams.audio[0]):
                chunks.extend(r.to_ndarray().reshape(-1) for r in rs.resample(fr))
            chunks.extend(r.to_ndarray().reshape(-1) for r in rs.resample(None))
        y = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
        if len(y) < SR // 2:
            raise ValueError(f"audio too short: {len(y)} samples")
        out["wav"], out["dur"] = y, len(y) / SR
    return out


# ------------------------------------------------------------------------------------------------ voice
class Vad:
    def __init__(self):
        from silero_vad import get_speech_timestamps, load_silero_vad

        self.model = load_silero_vad()
        self.get_ts = get_speech_timestamps

    def __call__(self, y: np.ndarray) -> tuple[np.ndarray, float]:
        import torch

        ts = self.get_ts(torch.from_numpy(y), self.model, sampling_rate=SR)
        speech = np.concatenate([y[t["start"]: t["end"]] for t in ts]) if ts else y[:0]
        kept = len(speech) / SR
        if kept < MIN_SPEECH_S:
            return y, kept
        return speech, kept


def windows(y: np.ndarray) -> list[np.ndarray]:
    if len(y) <= WHOLE_MAX_S * SR:
        return [y]
    w, h = int(WIN_S * SR), int(HOP_S * SR)
    starts = list(range(0, len(y) - w + 1, h))
    if starts[-1] + w < len(y):
        starts.append(len(y) - w)
    return [y[s: s + w] for s in starts]


def quantise(seg: np.ndarray) -> np.ndarray:
    n = (len(seg) // QUANTUM) * QUANTUM
    if n == 0 or n == len(seg):
        return seg
    s = (len(seg) - n) // 2
    return seg[s: s + n]


def canonical_segments(y: np.ndarray) -> tuple[list[np.ndarray], dict]:
    global _VAD
    import torch

    if _VAD is None:
        torch.set_num_threads(1)
        _VAD = Vad()
    speech, kept = _VAD(y)
    segs = [quantise(s) for s in windows(speech)]
    return segs, {"dur": len(y) / SR, "speech": kept, "n_win": len(segs)}


def fbank(seg: np.ndarray) -> np.ndarray:
    """WeSpeaker input: 80-d Kaldi filterbank (25 ms / 10 ms, Hamming, no dither), mean-normalised, float32 (T, 80)."""
    import torch
    import torchaudio.compliance.kaldi as kaldi

    wav = torch.from_numpy(seg).unsqueeze(0) * (1 << 15)
    mat = kaldi.fbank(wav, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=SR,
                      window_type="hamming", use_energy=False)
    return (mat - mat.mean(dim=0)).numpy().astype(np.float32)


# ------------------------------------------------------------------------------------------------ face
def face_prep(rgb: np.ndarray) -> dict:
    """The loose image as BGR (face detection, attributes), resized to 224 (image-text encoders) and 160
    (FaceNet). Detection and alignment run on the GPU in the main process."""
    from PIL import Image

    im = Image.fromarray(rgb)
    return {
        "bgr": np.ascontiguousarray(rgb[:, :, ::-1]),
        "r224": np.asarray(im.resize((224, 224)), np.uint8),  # PIL default filter
        "fn": np.asarray(im.resize((160, 160), Image.BILINEAR), np.uint8),
    }
