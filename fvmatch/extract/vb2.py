"""VoxBlink2-pretrained WeSpeaker speaker encoder (pass `voice_vb2`).

  vb2_samr100ft   WeSpeaker SimAM-ResNet100 pretrained on VoxBlink2 and fine-tuned on VoxCeleb2 (official WeSpeaker
                  runtime model, https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md; the ONNX file
                  is pinned by sha256 and read from <data root>/models/wespeaker_vb2/)

Recipe as wespeaker_r293: canonical segments, 80-d Kaldi fbank, ONNX graph converted with onnx2torch, fp16;
clip = L2(mean of L2 segment embeddings). The encoder is used frozen.
"""

from __future__ import annotations

import hashlib

import numpy as np

from fvmatch import paths
from fvmatch.extract.common import DEVICE, TIMER, groups_by_len, l2n

VB2_MODELS = {"vb2_samr100ft": ("voxblink2_samresnet100_ft.onnx",
                                "c745571610ae105494a122e0597e5806e3f2e5de5a77e9ba91c915572e41861a")}
VB2_OUTPUTS = tuple(VB2_MODELS)


def _fix_clip(m):
    """onnx2torch reads an absent optional Clip bound (input name '') as a dynamic tensor and refuses it: drop
    trailing empty inputs, and give an empty min that precedes a max a constant -inf (same arithmetic)."""
    import onnx
    from onnx import helper

    for i, node in enumerate(m.graph.node):
        if node.op_type != "Clip":
            continue
        ins = list(node.input)
        while ins and ins[-1] == "":
            ins.pop()
        if len(ins) == 3 and ins[1] == "":
            ins[1] = f"_clip_min_{i}"
            m.graph.initializer.append(helper.make_tensor(ins[1], onnx.TensorProto.FLOAT, [], [float("-inf")]))
        del node.input[:]
        node.input.extend(ins)
    return m


class VoiceVB2GPU:
    def __init__(self):
        import onnx
        import torch
        from onnx2torch import convert

        self.torch = torch
        self.models, self.meta = {}, {}
        for name, (fname, sha) in VB2_MODELS.items():
            p = paths.models() / "wespeaker_vb2" / fname
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != sha:
                raise RuntimeError(f"{p}: sha256 {got} != pinned {sha}")
            self.models[name] = convert(_fix_clip(onnx.load(p))).eval().to(DEVICE).half()
            self.meta[name] = {"checkpoint": f"WeSpeaker {fname} sha256 {sha}",
                               "training_data": "VoxBlink2; fine-tuned on VoxCeleb2 dev",
                               "runtime": "onnx2torch conversion of the ONNX graph, fp16"}

    def _embed(self, model, fbanks: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        out: list = [None] * len(fbanks)
        for part in groups_by_len([len(f) for f in fbanks]):
            x = torch.from_numpy(np.stack([fbanks[i] for i in part])).to(DEVICE).half()
            with torch.no_grad():
                e = model(x).float().cpu().numpy()
            for k, i in enumerate(part):
                out[i] = e[k]
        return out

    def __call__(self, items: list[dict]) -> dict[str, np.ndarray]:
        fb, owner = [], []
        for bi, it in enumerate(items):
            fb.extend(it["fbank"])
            owner.extend([bi] * len(it["fbank"]))
        owner = np.asarray(owner)
        out = {}
        for name, m in self.models.items():
            w = l2n(np.stack(TIMER(name, self._embed, m, fb)))
            out[name] = np.concatenate([l2n(w[owner == bi].mean(0)) for bi in range(len(items))])
        return out
