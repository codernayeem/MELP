"""Speaker encoders on the canonical segments (pass `voice`) and the language-ID filter.

  wespeaker_r293 / wespeaker_r34   WeSpeaker ResNet-293 / ResNet-34 (VoxCeleb2 dev), the published ONNX graphs
                                   converted to torch with onnx2torch (same weights), fp16, 80-d fbank input
  ecapa_sb                         speechbrain spkrec-ecapa-voxceleb (VoxCeleb1 + 2), fp32
  vb2_samr100ft                    WeSpeaker SimAM-ResNet100 pretrained on VoxBlink2 and fine-tuned on VoxCeleb2
                                   (pass `voice_vb2`, fvmatch.extract.vb2)
  clip embedding = L2(mean of the L2-normalised segment embeddings)

  lid   speechbrain VoxLingua107 ECAPA language ID on the whole clip. Used only on external training data, to DROP
        Bengali audio (and paired face frames for unified video files like VoxCeleb2); it produces no feature for the model.
"""

from __future__ import annotations

import os

import numpy as np

from fvmatch.extract.common import DEVICE, TIMER, groups_by_len, l2n, sorted_batches
from fvmatch.paths import model_cache

WESPEAKER = {
    "wespeaker_r293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
                       "voxceleb_resnet293_LM.onnx"),
    "wespeaker_r34": ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "f0c48c298fd835726c27956a5d617bad7115627e",
                      "voxceleb_resnet34_LM.onnx"),
}
ECAPA_SB = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")
LID = ("speechbrain/lang-id-voxlingua107-ecapa", "0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9")
VOICE_OUTPUTS = ("wespeaker_r293", "wespeaker_r34", "ecapa_sb")


class WeSpeakerTorch:
    def __init__(self, name: str):
        import onnx
        import torch
        from huggingface_hub import hf_hub_download
        from onnx2torch import convert

        repo, rev, fname = WESPEAKER[name]
        self.model = convert(onnx.load(hf_hub_download(repo, fname, revision=rev))).eval().to(DEVICE).half()
        self.torch = torch
        self.meta = {"checkpoint": f"hf:{repo}@{rev}/{fname}", "training_data": "VoxCeleb2 dev (5,994 speakers)",
                     "runtime": "onnx2torch conversion of the ONNX graph, fp16"}

    def __call__(self, fbanks: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(fbanks)
        for part in groups_by_len([len(f) for f in fbanks]):
            x = torch.from_numpy(np.stack([fbanks[i] for i in part])).to(DEVICE).half()
            with torch.no_grad():
                e = self.model(x).float().cpu().numpy()
            for k, i in enumerate(part):
                out[i] = e[k]
        return out


class EcapaSB:
    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from speechbrain.inference.speaker import EncoderClassifier

        src = snapshot_download(ECAPA_SB[0], revision=ECAPA_SB[1])
        self.enc = EncoderClassifier.from_hparams(source=src, savedir=os.path.join(model_cache(), "sb_ecapa"),
                                                  run_opts={"device": DEVICE})
        self.torch = torch
        self.meta = {"checkpoint": f"hf:{ECAPA_SB[0]}@{ECAPA_SB[1]}", "training_data": "VoxCeleb1 + VoxCeleb2"}

    def __call__(self, segs: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        emb: list = [None] * len(segs)
        for part in groups_by_len([len(s) for s in segs]):
            with torch.no_grad():
                e = self.enc.encode_batch(torch.from_numpy(np.stack([segs[i] for i in part])))
            e = e.reshape(len(part), -1).float().cpu().numpy()
            for k, i in enumerate(part):
                emb[i] = e[k]
        return emb


def _padded(wavs: list[np.ndarray], idx: list[int]):
    import torch

    lens = torch.tensor([len(wavs[i]) for i in idx], dtype=torch.float)
    m = int(lens.max())
    b = torch.zeros(len(idx), m)
    for j, i in enumerate(idx):
        b[j, : len(wavs[i])] = torch.from_numpy(wavs[i])
    return b, lens / m


class LangId:
    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from speechbrain.inference.classifiers import EncoderClassifier

        src = snapshot_download(LID[0], revision=LID[1])
        self.clf = EncoderClassifier.from_hparams(source=src, savedir=os.path.join(model_cache(), "lid"),
                                                  run_opts={"device": DEVICE})
        self.torch = torch
        enc = self.clf.hparams.label_encoder
        self.labels = [enc.ind2lab[i] for i in range(len(enc.ind2lab))]
        bn = [i for i, lab in enumerate(self.labels) if lab.split(":")[0].strip().lower() in {"bn", "bengali"}]
        if len(bn) != 1:
            raise RuntimeError(f"Bengali label not found uniquely in the language-ID labels: {bn}")
        self.bn = bn[0]

    def __call__(self, wavs: list[np.ndarray]) -> list[tuple[str, float]]:
        """(top-1 label, P(Bengali)) per clip."""
        res: list = [None] * len(wavs)
        for idx in sorted_batches([len(w) for w in wavs], 16, max_padded=120 * 16000):
            b, rel = _padded(wavs, idx)
            with self.torch.no_grad():
                logp = self.clf.classify_batch(b, rel)[0]
            p = logp.exp().float().cpu().numpy()
            for k, i in enumerate(idx):
                res[i] = (self.labels[int(p[k].argmax())], float(p[k, self.bn]))
        return res


class VoiceGPU:
    def __init__(self):
        self.r293 = WeSpeakerTorch("wespeaker_r293")
        self.r34 = WeSpeakerTorch("wespeaker_r34")
        self.ecapa = EcapaSB()
        self.meta = {"wespeaker_r293": self.r293.meta, "wespeaker_r34": self.r34.meta, "ecapa_sb": self.ecapa.meta}

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        segs, fb, owner = [], [], []
        for bi, it in enumerate(items):
            segs.extend(it["segs"])
            fb.extend(it["fbank"])
            owner.extend([bi] * len(it["segs"]))
        owner = np.asarray(owner)
        raw = {"wespeaker_r293": TIMER("r293", self.r293, fb), "wespeaker_r34": TIMER("r34", self.r34, fb),
               "ecapa_sb": TIMER("ecapa_sb", self.ecapa, segs)}
        out = {}
        for n, seg_emb in raw.items():
            w = l2n(np.stack(seg_emb))
            out[n] = np.concatenate([l2n(w[owner == bi].mean(0)) for bi in range(len(items))])
        return out
