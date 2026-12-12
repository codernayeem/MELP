"""Face detection / alignment and the face-recognition encoders (pass `face`).

Faces are loose crops. For detection the image is padded by 56 px and upscaled 2x, SCRFD (insightface buffalo_l
det_10g) runs at 640x640, and the face with the best det_score x area x centrality is kept. ArcFace takes the 5-point
aligned 112x112 crop (insightface norm_crop); without a detection, a centred 70% square resized to 112.

  facenet        InceptionResnetV1, VGGFace2 weights (facenet-pytorch): loose image resized to 160x160 (bilinear),
                 (x - 0.5) / 0.5, fp32, L2
  arcface_r100   insightface antelopev2 glintr100 (Glint360K) on the aligned crop, flip averaging
                 L2(L2(e(x)) + L2(e(mirror x)))
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fvmatch.extract.common import DEVICE, TIMER, check_session, l2n, ort_preload

PAD, UPSCALE, DET_SIZE, FALLBACK_FRACTION = 56, 2.0, (640, 640), 0.7
INSIGHTFACE_RELEASE = "https://github.com/deepinsight/insightface/releases/download/v0.7/{}.zip"
FACENET_WEIGHTS = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"
FACE_OUTPUTS = ("facenet", "arcface_r100")


def ensure_model_pack(name: str) -> Path:
    """An insightface model pack from the official GitHub release (nested folders flattened)."""
    root = Path(os.path.expanduser("~/.insightface/models"))
    dst = root / name
    if dst.exists() and list(dst.glob("*.onnx")):
        return dst
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / f"{name}.zip"
    urllib.request.urlretrieve(INSIGHTFACE_RELEASE.format(name), zpath)
    tmp = root / f"{name}_tmp"
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(tmp)
    dst.mkdir(exist_ok=True)
    for onnx in tmp.rglob("*.onnx"):
        shutil.move(str(onnx), dst / onnx.name)
    shutil.rmtree(tmp)
    return dst


@dataclass
class Detection:
    aligned: np.ndarray  # 112x112x3 BGR
    ok: bool
    det_score: float
    bbox: np.ndarray  # original image coordinates
    kps: np.ndarray | None


class Aligner:
    def __init__(self):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=ort_preload())
        self.app.prepare(ctx_id=0, det_size=DET_SIZE)
        check_session(self.app.det_model.session, "det_10g.onnx")

    def __call__(self, img_bgr: np.ndarray) -> Detection:
        from insightface.utils import face_align

        h, w = img_bgr.shape[:2]
        padded = cv2.copyMakeBorder(img_bgr, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
        big = cv2.resize(padded, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
        bboxes, kpss = self.app.det_model.detect(big, max_num=0, metric="default")
        if bboxes is not None and len(bboxes):
            cx, cy = big.shape[1] / 2, big.shape[0] / 2
            best, best_val = 0, -1.0
            for i, b in enumerate(bboxes):
                area = (b[2] - b[0]) * (b[3] - b[1])
                dist = np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) / max(cx, cy)
                val = b[4] * area * max(0.0, 1.0 - dist)
                if val > best_val:
                    best, best_val = i, val
            kps_big = kpss[best]
            aligned = face_align.norm_crop(big, kps_big, image_size=112)
            to_orig = lambda p: p / UPSCALE - PAD  # noqa: E731
            return Detection(aligned, True, float(bboxes[best][4]), to_orig(bboxes[best][:4].reshape(2, 2)).ravel(),
                             to_orig(kps_big))
        side = int(min(h, w) * FALLBACK_FRACTION)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = cv2.resize(img_bgr[y0: y0 + side, x0: x0 + side], (112, 112))
        return Detection(crop, False, 0.0, np.array([x0, y0, x0 + side, y0 + side], float), None)


class InsightFaceRecognizer:
    """ArcFace ONNX from an insightface pack; flip averaging."""

    def __init__(self, pack: str, file_hint: str):
        from insightface.model_zoo import get_model

        d = ensure_model_pack(pack)
        cand = sorted(d.glob(f"*{file_hint}*.onnx"))
        if not cand:
            raise FileNotFoundError(f"{file_hint} not in {d}")
        self.model = get_model(str(cand[0]), providers=ort_preload())
        self.model.prepare(ctx_id=0)
        check_session(self.model.session, cand[0].name)

    def __call__(self, crops_bgr: np.ndarray) -> np.ndarray:
        a = self.model.get_feat(list(crops_bgr))
        b = self.model.get_feat(list(crops_bgr[:, :, ::-1]))
        return l2n(l2n(a) + l2n(b))


class FaceGPU:
    def __init__(self):
        import torch
        from facenet_pytorch import InceptionResnetV1

        self.torch = torch
        self.aligner = Aligner()
        self.pool = ThreadPoolExecutor(6)  # ONNX Runtime releases the GIL: overlap per-image detection
        self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
        self.arcface = InsightFaceRecognizer("antelopev2", "glintr100")
        crop = "SCRFD det_10g on a 2x upscale of the 56 px padded image; norm_crop 112 (5-point); flip averaging"
        self.meta = {
            "facenet": {"checkpoint": FACENET_WEIGHTS, "training_data": "VGGFace2",
                        "preprocessing": "loose image PIL resize (160,160) bilinear, (x-0.5)/0.5; L2; fp32"},
            "arcface_r100": {"checkpoint": "insightface antelopev2/glintr100.onnx",
                             "source": INSIGHTFACE_RELEASE.format("antelopev2"), "training_data": "Glint360K",
                             "preprocessing": crop},
        }

    def _detect(self, bgr: np.ndarray) -> dict:
        det = self.aligner(bgr)
        return {"crop": det.aligned, "aligned": bool(det.ok)}

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        dets = TIMER("detect", lambda: list(self.pool.map(self._detect, [it["bgr"] for it in items])))
        for it, d in zip(items, dets, strict=True):
            it.update(d)
        fn = (np.stack([it["fn"] for it in items]).astype(np.float32) / 255.0 - 0.5) / 0.5
        crops = np.stack([it["crop"] for it in items])

        def facenet():
            f = []
            with torch.no_grad():
                for i in range(0, len(items), 64):
                    x = torch.from_numpy(fn[i: i + 64].transpose(0, 3, 1, 2).copy()).to(DEVICE)
                    f.append(self.facenet(x).float().cpu().numpy())
            return l2n(np.concatenate(f))

        out = {"facenet": TIMER("facenet", facenet)}
        out["arcface_r100"] = TIMER("arcface_r100", lambda: np.concatenate(
            [self.arcface(crops[i: i + 128]) for i in range(0, len(crops), 128)]))
        return out
