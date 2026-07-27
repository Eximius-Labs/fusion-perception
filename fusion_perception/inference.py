"""Fusion Perception v0.1 — the "perceive" path.

A frozen DINO backbone (DINOv2 ViT-B/14, Apache-2.0) with light task heads, complementary to
Fusion Embedding's "search" path. Two capabilities:

    from inference import FusionPerception
    fp = FusionPerception.from_pretrained("EximiusLabs/fusion-perception-1-preview")

    d = fp.embed_place(image)                 # 768-d place descriptor (L2-norm) -> re-loc index
    mask = fp.segment(image, domain="driving")  # per-pixel class ids (general | driving)

Place recognition uses the frozen backbone's CLS token directly (no trained weights) and beats a
semantic embedding base on viewpoint/lighting retrieval. Segmentation runs a small trained linear
head (this repo's weights) on the frozen dense features. The backbone is never fine-tuned.

Requires: torch, torchvision, transformers>=4.57, huggingface_hub, numpy, pillow.
The DINOv2 backbone downloads from its own repository (Apache-2.0).
"""
from __future__ import annotations

import json
import os
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_BACKBONE = "facebook/dinov2-base"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class FusionPerception:
    def __init__(self, root: str, device: str = "cuda", backbone: Optional[str] = None):
        from transformers import AutoModel, AutoImageProcessor
        import torchvision.transforms as T

        self.root = root
        self.cfg = json.load(open(os.path.join(root, "config.json")))
        self.device = device
        self.backbone_id = backbone or self.cfg.get("backbone", DEFAULT_BACKBONE)

        # frozen DINO backbone
        self.model = AutoModel.from_pretrained(self.backbone_id, dtype=torch.float16).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.nreg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.patch = int(getattr(self.model.config, "patch_size", 14))

        # place-recognition preprocessing = the backbone's native processor (matches the descriptor)
        self.proc = AutoImageProcessor.from_pretrained(self.backbone_id)
        # segmentation preprocessing = fixed-resolution ImageNet-normalized (matches head training)
        self.seg_res = int(self.cfg.get("seg_img_res", 448))
        self.seg_tf = T.Compose([T.Resize((self.seg_res, self.seg_res),
                                           interpolation=T.InterpolationMode.BILINEAR),
                                 T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

        # trained segmentation heads (this repo)
        self.heads = {}
        for domain, spec in self.cfg.get("seg_heads", {}).items():
            ck = torch.load(os.path.join(root, spec["file"]), map_location="cpu", weights_only=False)
            hc = ck["config"]; head = nn.Conv2d(hc["feat_dim"], hc["n_classes"], 1)
            head.load_state_dict({k: v.float() for k, v in ck["head"].items()})
            self.heads[domain] = {"head": head.to(device).eval(), "cfg": hc}

        # projector into the Fusion Embedding shared space (language-searchable geometry)
        self.projector = None
        pspec = self.cfg.get("projector")
        if pspec and os.path.exists(os.path.join(root, pspec["file"])):
            pk = torch.load(os.path.join(root, pspec["file"]), map_location="cpu", weights_only=False)
            proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 1024), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(1024, int(pspec.get("out_dim", 2048))))
            proj.load_state_dict({k: v.float() for k, v in pk["proj"].items()})
            self.projector = proj.to(device).eval()

    @classmethod
    def from_pretrained(cls, repo_or_path: str, device: str = "cuda", **kw) -> "FusionPerception":
        if os.path.isdir(repo_or_path):
            root = repo_or_path
        else:
            from huggingface_hub import snapshot_download
            root = snapshot_download(repo_or_path)
        return cls(root, device=device, **kw)

    # ---------------------------------------------------------------- place recognition
    @torch.no_grad()
    def embed_place(self, image) -> torch.Tensor:
        """Frozen CLS place descriptor for a PIL image (or list): [768] (or [B,768]), L2-normalized.
        Index these and rank by cosine for visual re-localization / 'have I been here before'."""
        one = not isinstance(image, (list, tuple))
        pils = [image] if one else list(image)
        pv = self.proc(images=[p.convert("RGB") for p in pils], return_tensors="pt")["pixel_values"]
        hs = self.model(pixel_values=pv.to(self.device, torch.float16)).last_hidden_state
        d = F.normalize(hs[:, 0].float(), dim=-1).cpu()
        return d[0] if one else d

    # ---------------------------------------------------------------- shared space (Fusion Embedding)
    @torch.no_grad()
    def embed_shared(self, image) -> torch.Tensor:
        """Project the geometric DINO descriptor into the Fusion Embedding shared space (2048-d),
        L2-normalized. Language-searchable and cross-modal (comparable to fusion-embedding-2's text,
        image, audio, thermal, motion) while retaining a place-recognition edge over the base image
        path. Requires the projector head (config['projector'])."""
        if self.projector is None:
            raise RuntimeError("projector not loaded; this repo has no projector head")
        one = not isinstance(image, (list, tuple))
        pils = [image] if one else list(image)
        pv = self.proc(images=[p.convert("RGB") for p in pils], return_tensors="pt")["pixel_values"]
        cls = self.model(pixel_values=pv.to(self.device, torch.float16)).last_hidden_state[:, 0].float()
        cls = F.normalize(cls, dim=-1)
        e = F.normalize(self.projector(cls), dim=-1).cpu()
        return e[0] if one else e

    # ---------------------------------------------------------------- segmentation
    @torch.no_grad()
    def segment(self, image, domain: str = "general", out_size: Optional[int] = None) -> np.ndarray:
        """Per-pixel class ids for a PIL image. domain in the shipped heads (e.g. 'general','driving').
        out_size sets the returned mask side (default: the input's own size)."""
        if domain not in self.heads:
            raise ValueError(f"no '{domain}' head; available: {list(self.heads)}")
        pil = image.convert("RGB")
        pv = self.seg_tf(pil).unsqueeze(0).to(self.device, torch.float16)
        hs = self.model(pixel_values=pv).last_hidden_state
        hp = self.seg_res // self.patch
        tok = hs[:, 1 + self.nreg:].reshape(1, hp, hp, -1).permute(0, 3, 1, 2).float()   # [1,D,hp,hp]
        logits = self.heads[domain]["head"](tok)                                          # [1,C,hp,hp]
        size = out_size or pil.size[1]                                                    # H of original
        logits = F.interpolate(logits, size=(size, out_size or pil.size[0]), mode="bilinear",
                               align_corners=False)
        return logits.argmax(1)[0].cpu().numpy()


if __name__ == "__main__":
    import numpy as np
    from PIL import Image
    fp = FusionPerception.from_pretrained(os.path.dirname(os.path.abspath(__file__)))
    img = Image.fromarray((np.random.rand(240, 320, 3) * 255).astype("uint8"))
    print("place descriptor:", tuple(fp.embed_place(img).shape))
    print("segment(general):", fp.segment(img, "general").shape,
          "| segment(driving):", fp.segment(img, "driving").shape)
