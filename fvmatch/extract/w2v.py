"""wav2vec2-large-robust based voice embeddings (passes `voice_w2v`, `voice_emo`).

  aud24_l6, aud24_l12, aud24_l18   audeering wav2vec2-large-robust-24-ft-age-gender: mean over time of transformer
                                   layers 6, 12 and 18
  audemo_l6                        audeering wav2vec2-large-robust-12-ft-emotion-msp-dim: mean over time of layer 6

Input: the whole clip (centre 30 s if longer), Wav2Vec2Processor normalisation per clip, length-sorted zero-padded
batches with an attention mask, mean pooling over the valid frames only, fp16; outputs L2-normalised. Only the
wav2vec2 backbones are used (frozen); their heads are not.
"""

from __future__ import annotations

import numpy as np

from fvmatch.extract.common import DEVICE, TIMER, l2n, sorted_batches

SR = 16000
AUD_MAX_SEC = 30
AUDEERING6 = ("audeering/wav2vec2-large-robust-6-ft-age-gender", "a681b720dafd12b9dd7b6d13fb437c7b6b197fd3")
AUDEERING24 = ("audeering/wav2vec2-large-robust-24-ft-age-gender", "bad2737f529168bc3d3fcd97edfaba9583c7d36d")
AUDEMO = ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "6eba34a2485ea31cb03600241787c3a5edab8626")
W2V_LAYERS, EMO_LAYERS = (6, 12, 18), (6,)
W2V_OUTPUTS = tuple(f"aud24_l{k}" for k in W2V_LAYERS)
EMO_OUTPUTS = tuple(f"audemo_l{k}" for k in EMO_LAYERS)


def centre_crop(wav: np.ndarray, max_samples: int) -> np.ndarray:
    n = len(wav)
    if n <= max_samples:
        return wav
    s = (n - max_samples) // 2
    return wav[s: s + max_samples]


class _LayersGPU:
    repo: tuple[str, str]
    layers: tuple[int, ...]
    prefix: str
    processor_repo: tuple[str, str]

    def __init__(self):
        import torch
        from transformers import Wav2Vec2Model, Wav2Vec2Processor

        self.torch = torch
        self.batch, self.max_padded = 16, 16 * SR * 12
        self.proc = Wav2Vec2Processor.from_pretrained(self.processor_repo[0], revision=self.processor_repo[1])
        self.backbone = Wav2Vec2Model.from_pretrained(self.repo[0], revision=self.repo[1]).to(DEVICE).eval().half()
        self.meta = {f"{self.prefix}{k}": {"checkpoint": f"hf:{self.repo[0]}@{self.repo[1]}",
                                           "pooling": f"mean over valid frames of hidden_states[{k}]"}
                     for k in self.layers}

    def _run(self, wavs: list[np.ndarray]) -> dict[str, np.ndarray]:
        torch = self.torch
        n = len(wavs)
        out = {f"{self.prefix}{k}": np.zeros((n, 1024), np.float32) for k in self.layers}
        clips = [self.proc(centre_crop(w, AUD_MAX_SEC * SR), sampling_rate=SR)["input_values"][0].astype(np.float32)
                 for w in wavs]
        for idx in sorted_batches([len(c) for c in clips], self.batch, self.max_padded):
            L = max(len(clips[i]) for i in idx)
            x = np.zeros((len(idx), L), np.float32)
            mask = np.zeros((len(idx), L), np.int64)
            for k, i in enumerate(idx):
                x[k, : len(clips[i])] = clips[i]
                mask[k, : len(clips[i])] = 1
            lens = torch.tensor([len(clips[i]) for i in idx], device=DEVICE)
            with torch.no_grad():
                xt, mt = torch.from_numpy(x).to(DEVICE).half(), torch.from_numpy(mask).to(DEVICE)
                hs = self.backbone(xt, attention_mask=mt, output_hidden_states=True).hidden_states
                flen = self.backbone._get_feat_extract_output_lengths(lens)
                for k in self.layers:
                    h = hs[k]
                    m = (torch.arange(h.shape[1], device=DEVICE)[None, :] < flen[:, None]).to(h.dtype)[..., None]
                    out[f"{self.prefix}{k}"][idx] = ((h.float() * m).sum(1) / m.sum(1).float()).cpu().numpy()
        return {k: l2n(v) for k, v in out.items()}

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        return TIMER(self.prefix, self._run, [np.asarray(it["wav"], np.float32) for it in items])


class VoiceW2VGPU(_LayersGPU):
    repo, layers, prefix = AUDEERING24, W2V_LAYERS, "aud24_l"
    processor_repo = AUDEERING6  # the same processor settings; the age/gender attribute pass uses this one too


class VoiceEmotionGPU(_LayersGPU):
    repo, layers, prefix, processor_repo = AUDEMO, EMO_LAYERS, "audemo_l", AUDEMO
