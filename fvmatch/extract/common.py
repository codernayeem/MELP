"""Shared helpers of the extraction passes: batching, timing, GPU checks."""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

DEVICE = "cuda"
SEG_BATCH = 32
ORT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
_PRELOADED = False


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, np.float32))
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cap_gpu_memory(fraction: float = 0.85) -> None:
    """Fail with an out-of-memory error instead of paging GPU memory to system RAM."""
    import torch

    torch.cuda.set_per_process_memory_fraction(fraction)


def ort_preload() -> list[str]:
    """Load CUDA/cuDNN from the torch wheels before ONNX Runtime looks for them."""
    global _PRELOADED
    if not _PRELOADED:
        import importlib

        importlib.import_module("torch")
        ort = importlib.import_module("onnxruntime")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        _PRELOADED = True
    return list(ORT_PROVIDERS)


def check_session(session, name: str) -> None:
    """ONNX Runtime falls back to the CPU silently when its CUDA build does not match; refuse that."""
    import torch

    if torch.cuda.is_available() and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"{name}: ONNX Runtime runs on {session.get_providers()} although a GPU is present")


def groups_by_len(lengths: list[int], size: int | None = None) -> list[list[int]]:
    """Indices grouped by exact length, chunked to `size` (default SEG_BATCH)."""
    size = size or SEG_BATCH
    g: dict[int, list[int]] = defaultdict(list)
    for i, n in enumerate(lengths):
        g[n].append(i)
    return [idx[j: j + size] for idx in g.values() for j in range(0, len(idx), size)]


def sorted_batches(lengths: list[int], size: int, max_padded: int | None = None) -> list[list[int]]:
    """Indices sorted by length, packed into batches of at most `size` items and (if given) at most `max_padded`
    padded samples (batch size x longest item). A single item is always allowed."""
    order = np.argsort(lengths, kind="stable").tolist()
    out: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) >= size or (max_padded is not None and (len(cur) + 1) * lengths[i] > max_padded)):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


class Timer:
    """Accumulated wall time per component (synchronises CUDA so GPU work is attributed)."""

    def __init__(self):
        self.t: dict[str, float] = defaultdict(float)

    def __call__(self, name, fn, *a):
        import time

        import torch

        t0 = time.time()
        r = fn(*a)
        torch.cuda.synchronize()
        self.t[name] += time.time() - t0
        return r


TIMER = Timer()


def hf_cache_note() -> str:
    return os.environ.get("HF_HOME", "~/.cache/huggingface")
