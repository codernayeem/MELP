"""Image-text (CLIP-type) image towers on the loose face image (pass `face_clip`).

  clip_vith14     OpenCLIP ViT-H/14, laion/CLIP-ViT-H-14-laion2B-s32B-b79K: projected image embedding (1024)
  farl_b16        FaRL ViT-B/16 (CLIP trained on LAION-Face 20M): projected image embedding (512); the OpenAI-format
                  weights are mapped onto transformers CLIPVisionModelWithProjection
  pe_core_l14     Meta Perception Encoder PE-Core L/14 336 (timm): CLIP image projection (1024), input resized
                  224 -> 336 bicubic
  metaclip2_g14   Meta MetaCLIP 2 worldwide ViT-bigG/14 224 (timm): CLIP image projection (1280)

Input: the loose image resized to 224x224 (PIL default filter), each model's mean/std, fp16, no crop, no test-time
augmentation; outputs L2-normalised.
"""

from __future__ import annotations

import os
import urllib.request

import numpy as np

from fvmatch.extract.common import DEVICE, TIMER, l2n
from fvmatch.paths import model_cache

CLIP_H = ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "1c2b8495b28150b8a4922ee1c8edee224c284c0c")
FARL_URL = ("https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/"
            "FaRL-Base-Patch16-LAIONFace20M-ep64.pth")
FARL_SHA256 = "ab3534c4c2377a853926b99456fc4a10140ea092213b9c8d32458e06ec0961b7"
TIMM = {
    "pe_core_l14": ("vit_pe_core_large_patch14_336.fb", "e63206c8e3a0e9b699e40f31080eebd78fd2258e", 64),
    "metaclip2_g14": ("vit_gigantic_patch14_clip_224.metaclip2_worldwide", "e85b88ebaea5d5a01632a0e11e69978de3b9a817", 32),
}
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
CLIP_OUTPUTS = ("clip_vith14", "farl_b16", "pe_core_l14", "metaclip2_g14")


def farl_weights() -> str:
    import hashlib

    p = os.path.join(model_cache(), os.path.basename(FARL_URL))
    if not os.path.exists(p):
        urllib.request.urlretrieve(FARL_URL, p)
    with open(p, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != FARL_SHA256:
        raise RuntimeError(f"{p}: sha256 {got} != {FARL_SHA256}")
    return p


def farl_state_dict(path: str) -> dict:
    """OpenAI CLIP visual keys -> transformers CLIPVisionModelWithProjection keys."""
    import torch

    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    v = {k[len("visual."):]: t for k, t in sd.items() if k.startswith("visual.")}
    out = {
        "vision_model.embeddings.class_embedding": v["class_embedding"],
        "vision_model.embeddings.position_embedding.weight": v["positional_embedding"],
        "vision_model.embeddings.patch_embedding.weight": v["conv1.weight"],
        "vision_model.pre_layrnorm.weight": v["ln_pre.weight"], "vision_model.pre_layrnorm.bias": v["ln_pre.bias"],
        "vision_model.post_layernorm.weight": v["ln_post.weight"], "vision_model.post_layernorm.bias": v["ln_post.bias"],
        "visual_projection.weight": v["proj"].T.contiguous(),
    }
    n = 1 + max(int(k.split(".")[2]) for k in v if k.startswith("transformer.resblocks."))
    for i in range(n):
        s, d = f"transformer.resblocks.{i}.", f"vision_model.encoder.layers.{i}."
        for a, b in (("ln_1", "layer_norm1"), ("ln_2", "layer_norm2"), ("mlp.c_fc", "mlp.fc1"),
                     ("mlp.c_proj", "mlp.fc2"), ("attn.out_proj", "self_attn.out_proj")):
            out[d + b + ".weight"], out[d + b + ".bias"] = v[s + a + ".weight"], v[s + a + ".bias"]
        for name, w, bias in zip(("q", "k", "v"), v[s + "attn.in_proj_weight"].chunk(3),
                                 v[s + "attn.in_proj_bias"].chunk(3)):
            out[d + f"self_attn.{name}_proj.weight"], out[d + f"self_attn.{name}_proj.bias"] = w, bias
    return out


def load_farl(path: str):
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    cfg = CLIPVisionConfig(hidden_size=768, intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
                           image_size=224, patch_size=16, projection_dim=512, hidden_act="quick_gelu")
    m = CLIPVisionModelWithProjection(cfg)
    missing, unexpected = m.load_state_dict(farl_state_dict(path), strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"FaRL mapping: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return m


class FaceClipGPU:
    BATCH = 64

    def __init__(self):
        import timm
        import torch
        from transformers import CLIPVisionModelWithProjection

        self.torch = torch
        self.cliph = CLIPVisionModelWithProjection.from_pretrained(CLIP_H[0], revision=CLIP_H[1],
                                                                   dtype=torch.float16).to(DEVICE).eval()
        self.farl = load_farl(farl_weights()).half().to(DEVICE).eval()
        self.timm, self.cfg = {}, {}
        for k, (name, rev, bs) in TIMM.items():
            m = timm.create_model(name, pretrained=True, pretrained_cfg_overlay={"hf_hub_id": f"timm/{name}@{rev}"})
            self.timm[k] = m.half().to(DEVICE).eval()
            c = m.pretrained_cfg
            self.cfg[k] = (c["input_size"][1], c["mean"], c["std"], bs)
        prep = "loose image PIL resize 224x224, no crop"
        self.meta = {
            "clip_vith14": {"checkpoint": f"hf:{CLIP_H[0]}@{CLIP_H[1]}", "training_data": "LAION-2B (English)",
                            "preprocessing": f"{prep}; CLIP mean/std; fp16; image_embeds (1024), L2"},
            "farl_b16": {"checkpoint": f"{FARL_URL} sha256 {FARL_SHA256}", "training_data": "LAION-Face 20M",
                         "preprocessing": f"{prep}; CLIP mean/std; fp16; image_embeds (512), L2"},
            **{k: {"checkpoint": f"hf:timm/{n}@{r}", "preprocessing": f"{prep}; timm pretrained_cfg mean/std; fp16; "
                   "CLIP image projection, L2"} for k, (n, r, _) in TIMM.items()},
        }

    def _norm(self, x, mean, std):
        torch = self.torch
        m = torch.tensor(mean, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
        s = torch.tensor(std, device=DEVICE, dtype=torch.float16).view(1, 3, 1, 1)
        return (x - m) / s

    def __call__(self, faces: list[dict]) -> dict[str, np.ndarray]:
        torch = self.torch
        r224 = np.stack([f["r224"] for f in faces])
        out = {k: [] for k in CLIP_OUTPUTS}
        for i in range(0, len(r224), self.BATCH):
            x = torch.from_numpy(r224[i: i + self.BATCH]).to(DEVICE).permute(0, 3, 1, 2).half() / 255.0
            with torch.no_grad():
                xc = self._norm(x, CLIP_MEAN, CLIP_STD)
                out["clip_vith14"].append(TIMER("clip_vith14", lambda: self.cliph(pixel_values=xc).image_embeds.float().cpu().numpy()))
                out["farl_b16"].append(TIMER("farl_b16", lambda: self.farl(pixel_values=xc).image_embeds.float().cpu().numpy()))
        for k, m in self.timm.items():
            size, mean, std, bs = self.cfg[k]
            for i in range(0, len(r224), bs):
                x = torch.from_numpy(r224[i: i + bs]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
                if size != 224:
                    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
                mu = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
                sd = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
                xn = ((x - mu) / sd).half()
                with torch.no_grad():
                    out[k].append(TIMER(k, lambda m=m, xn=xn: m(xn).float().cpu().numpy()))
        return {k: l2n(np.concatenate(v)).astype(np.float16) for k, v in out.items()}
