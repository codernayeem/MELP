"""Fixed pretrained attribute predictors (passes `face_attr`, `voice_attr`). They are not identity encoders: their
outputs give the gender and age cues of the scorer (fvmatch.score) and the gender of external training identities.

  mivolo_v2              face [age_years, p_male]: iitolstykh/mivolo_v2 (transformers remote code with the `mivolo`
                         package). Face crop = the SCRFD box of fvmatch.extract.face.Aligner, clipped to the image;
                         the model's image processor letterboxes it to 384; body input empty; fp16.
  audeering_age_gender   voice [age_years, p_female, p_male, p_child]: audeering wav2vec2-large-robust-6-ft-age-gender
                         on the whole clip (centre 30 s if longer), processor normalisation, batches of equal
                         length (the model takes no attention mask), fp16; age = output x 100.
"""

from __future__ import annotations

import sys
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fvmatch.extract.common import DEVICE, TIMER
from fvmatch.extract.w2v import AUD_MAX_SEC, AUDEERING6, SR, centre_crop

MIVOLO = ("iitolstykh/mivolo_v2", "53393526c220e34cdd7b722b36d22b6f9e5f4241")
MIVOLO_GIT = "https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188"
FACE_ATTR_OUTPUTS = ("mivolo_v2",)
VOICE_ATTR_OUTPUTS = ("audeering_age_gender",)


def group_by_length(lengths: list[int], max_batch: int = 8) -> list[list[int]]:
    """Indices grouped by exact length (no padding, so no attention mask is needed)."""
    g: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        g.setdefault(n, []).append(i)
    return [ix[j: j + max_batch] for ix in g.values() for j in range(0, len(ix), max_batch)]


def _mivolo_compat() -> None:
    """The mivolo package was written for timm 0.8: provide its create_timm_model helper with timm 1.x and map the
    positional VOLO arguments back to keywords (timm 1.x inserted one). Weights unchanged."""
    if "mivolo.model.create_timm_model" in sys.modules:
        return
    import timm
    import timm.models.volo as v

    old = ["layers", "img_size", "in_chans", "num_classes", "global_pool", "patch_size", "stem_hidden_dim",
           "embed_dims", "num_heads", "downsamples", "outlook_attention", "mlp_ratio", "qkv_bias", "drop_rate",
           "attn_drop_rate", "drop_path_rate", "norm_layer", "post_layers", "use_aux_head", "use_mix_token",
           "pooling_scale"]
    orig = v.VOLO.__init__

    def init(self, *a, **k):
        k.update(dict(zip(old, a, strict=False)))
        return orig(self, **k)

    v.VOLO.__init__ = init
    import mivolo.model.mivolo_model  # noqa: F401  (registers mivolo_d1_384 with timm)

    m = types.ModuleType("mivolo.model.create_timm_model")
    m.create_model = lambda model_name, num_classes, in_chans, pretrained=False, **kw: timm.create_model(
        model_name, num_classes=num_classes, in_chans=in_chans, pretrained=False, **kw)
    sys.modules["mivolo.model.create_timm_model"] = m


class FaceAttrGPU:
    BATCH = 32

    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        from fvmatch.extract.face import Aligner

        _mivolo_compat()
        self.torch = torch
        self.aligner = Aligner()
        self.pool = ThreadPoolExecutor(6)
        repo, rev = MIVOLO
        self.model = AutoModelForImageClassification.from_pretrained(
            repo, revision=rev, trust_remote_code=True, dtype=torch.float16).to(DEVICE).eval()
        self.proc = AutoImageProcessor.from_pretrained(repo, revision=rev, trust_remote_code=True)
        self.body_zero = self.proc(images=[None])["pixel_values"][0]
        self.meta = {"mivolo_v2": {"checkpoint": f"hf:{repo}@{rev}", "code": MIVOLO_GIT,
                                   "columns": ["age_years", "p_male"]}}

    def _box(self, bgr: np.ndarray) -> np.ndarray:
        det = self.aligner(bgr)
        h, w = bgr.shape[:2]
        b = det.bbox.astype(np.float64).copy()
        b[[0, 2]] = b[[0, 2]].clip(0, w)
        b[[1, 3]] = b[[1, 3]].clip(0, h)
        if b[2] - b[0] < 2 or b[3] - b[1] < 2:
            b = np.array([0, 0, w, h], np.float64)
        return b

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        imgs = [it["bgr"] for it in items]
        boxes = TIMER("attr_detect", lambda: list(self.pool.map(self._box, imgs)))

        def crop(im, b):
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            return im[y1:y2, x1:x2]

        def mivolo():
            out = []
            for i in range(0, len(items), self.BATCH):
                crops = [crop(im, b) for im, b in zip(imgs[i: i + self.BATCH], boxes[i: i + self.BATCH], strict=True)]
                x = self.proc(images=crops)["pixel_values"].to(DEVICE, torch.float16)
                body = self.body_zero.unsqueeze(0).expand(len(crops), -1, -1, -1).to(DEVICE, torch.float16)
                with torch.no_grad():
                    o = self.model(faces_input=x, body_input=body)
                p_male = o.raw_gender_output.float().softmax(-1)[:, 0]  # config gender_id2label: 0 = male
                out.append(torch.stack([o.age_output.float().reshape(-1), p_male], 1).cpu().numpy())
            return np.concatenate(out).astype(np.float32)

        return {"mivolo_v2": TIMER("mivolo_v2", mivolo)}


class AgeGenderModel:
    """The audeering age/gender model as its model card defines it."""

    @staticmethod
    def build():
        import torch
        import torch.nn as nn
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

        class ModelHead(nn.Module):
            def __init__(self, config, num_labels):
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, num_labels)

            def forward(self, features, **kwargs):
                x = self.dropout(features)
                x = torch.tanh(self.dense(x))
                x = self.dropout(x)
                return self.out_proj(x)

        class AgeGender(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.config = config
                self.wav2vec2 = Wav2Vec2Model(config)
                self.age = ModelHead(config, 1)
                self.gender = ModelHead(config, 3)
                self.init_weights()

            def forward(self, input_values):
                hidden_states = torch.mean(self.wav2vec2(input_values)[0], dim=1)
                return hidden_states, self.age(hidden_states), torch.softmax(self.gender(hidden_states), dim=1)

        return AgeGender


class VoiceAttrGPU:
    def __init__(self):
        import torch
        from transformers import Wav2Vec2Processor

        self.torch = torch
        repo, rev = AUDEERING6
        self.proc = Wav2Vec2Processor.from_pretrained(repo, revision=rev)
        self.aud = AgeGenderModel.build().from_pretrained(repo, revision=rev).to(DEVICE).eval().half()
        self.meta = {"audeering_age_gender": {"checkpoint": f"hf:{repo}@{rev}",
                                              "columns": ["age_years", "p_female", "p_male", "p_child"]}}

    def _audeering(self, wavs: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        res = np.zeros((len(wavs), 4), np.float32)
        clips = [centre_crop(w, AUD_MAX_SEC * SR) for w in wavs]
        for idx in group_by_length([len(c) for c in clips], 8):
            x = np.stack([self.proc(clips[i], sampling_rate=SR)["input_values"][0] for i in idx]).astype(np.float32)
            with torch.no_grad():
                _, age, gender = self.aud(torch.from_numpy(x).to(DEVICE).half())
            res[idx, 0] = age.float().cpu().numpy().reshape(-1) * 100.0
            res[idx, 1:] = gender.float().cpu().numpy()  # config id2label: 0 female, 1 male, 2 child
        return res

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        return {"audeering_age_gender": TIMER("audeering", self._audeering,
                                              [np.asarray(it["wav"], np.float32) for it in items])}
