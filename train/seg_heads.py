"""Dense segmentation linear-probe — DINOv2 vs DINOv3 (vs frozen base where feasible).

The retrieval probes tested DINO off its home turf. THIS is the eval that matches the
plan: freeze the backbone, extract per-patch features, train only a linear head (1x1 conv
D->classes), measure mIoU. Standard DINO dense-probe protocol. Backbones patched at
different grids are upsampled to a COMMON eval resolution so mIoU is comparable.

Domains (user: "all of the above") — staged:
  general  scene_parse_150 (ADE20K, 150 cls)      [available]
  driving  Chris1/cityscapes (19 cls)             [available]
  thermal  MFNet-class set                        [dataset TBD, handled separately]

Publishes nothing (in-house research use of gated DINOv3).
"""
import os as _osmod

import modal

app = modal.App("fusion-seg-probe")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy", "pillow",
                    "transformers>=4.57", "accelerate", "huggingface_hub", "datasets==2.21.0",
                    extra_index_url="https://download.pytorch.org/whl/cu124"))
volume = modal.Volume.from_name("fusion-data")
if _osmod.environ.get("HF_TOKEN"):
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": _osmod.environ["HF_TOKEN"],
                                        "HUGGING_FACE_HUB_TOKEN": _osmod.environ["HF_TOKEN"]})
else:
    hf_secret = modal.Secret.from_name("huggingface")

DINOV2 = "facebook/dinov2-base"
DINOV3 = "facebook/dinov3-vitb16-pretrain-lvd1689m"
IMG = 448              # input res (denser patch grid than 224)
EVAL_RES = 128         # common resolution for mIoU across backbones with different grids
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DATASETS = {
    "ade20k": {"hf": "sezer12138/ADE20k_Segementation", "img_col": "image", "mask_col": "annotated",
               "n_classes": 151, "ignore": 0, "train_split": "train", "val_split": "validation"},
    "cityscapes": {"hf": "Chris1/cityscapes", "img_col": "image", "mask_col": "semantic_segmentation",
                   "n_classes": 34, "ignore": 255, "train_split": "train", "val_split": "validation"},
}


def _backbone(model_id):
    import os
    import torch
    from transformers import AutoModel
    tok = os.environ.get("HF_TOKEN")
    model = AutoModel.from_pretrained(model_id, dtype=torch.float16, token=tok).to("cuda").eval()
    nreg = int(getattr(model.config, "num_register_tokens", 0) or 0)
    patch = int(getattr(model.config, "patch_size", 16))
    return model, nreg, patch


def _img_tf():
    import torchvision.transforms as T
    return T.Compose([T.Resize((IMG, IMG), interpolation=T.InterpolationMode.BILINEAR),
                      T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


@app.function(image=img, volumes={"/vol": volume}, secrets=[hf_secret],
              gpu="A100-80GB", memory=65536, timeout=4 * 3600, env={"HF_HOME": "/vol/hf"})
def seg_probe(dataset: str = "ade20k", model_id: str = DINOV3, tag: str = "dinov3",
              n_train: int = 2000, n_val: int = 500, epochs: int = 30,
              save_tag: str = "") -> dict:
    import json, os, time
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from PIL import Image
    import datasets as hfds

    cfg = DATASETS[dataset]
    t0 = time.time()
    tf = _img_tf()
    model, nreg, patch = _backbone(model_id)
    hp = IMG // patch                                    # patch grid side

    def prep_mask(pil):
        m = torch.from_numpy(np.array(pil.resize((EVAL_RES, EVAL_RES), Image.NEAREST))).long()
        if m.ndim == 3:
            m = m[..., 0]
        return m

    @torch.no_grad()
    def features(pil_imgs):
        pv = torch.stack([tf(p.convert("RGB")) for p in pil_imgs]).to("cuda", torch.float16)
        hs = model(pixel_values=pv).last_hidden_state    # [B, 1+reg+Np, D]
        tokens = hs[:, 1 + nreg:]                         # [B, Np, D]
        B, Np, D = tokens.shape
        return tokens.reshape(B, hp, hp, D).permute(0, 3, 1, 2).float()   # [B, D, hp, hp]

    def load_split(split_candidates, n):
        # true streaming over parquet shards: only the first ~n rows are fetched, so no
        # full-archive download (the script-based ADE20K blew the container disk).
        ds = None
        for sp in split_candidates:
            try:
                ds = hfds.load_dataset(cfg["hf"], split=sp, streaming=True,
                                       token=os.environ.get("HF_TOKEN"))
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError(f"no split among {split_candidates} for {cfg['hf']}")
        imgs, masks = [], []
        for ex in ds:
            im = ex[cfg["img_col"]]; mk = ex[cfg["mask_col"]]
            if im is None or mk is None:
                continue
            imgs.append(im.convert("RGB")); masks.append(prep_mask(mk))
            if len(imgs) >= n:
                break
        return imgs, torch.stack(masks)                  # masks [n, EVAL_RES, EVAL_RES]

    tr_imgs, tr_masks = load_split([cfg["train_split"], "train"], n_train)
    va_imgs, va_masks = load_split([cfg["val_split"], "val", "test"], n_val)
    print(f"{tag}/{dataset} loaded train {len(tr_imgs)} val {len(va_imgs)} grid {hp}x{hp} "
          f"{time.time()-t0:.0f}s", flush=True)

    # extract + cache dense features AT PATCH GRID (upsampling logits later keeps memory sane);
    # logits get bilinear-upsampled to EVAL_RES at train/eval so backbones with different grids align.
    def feat_bank(imgs):
        out = []
        for i in range(0, len(imgs), 32):
            out.append(features(imgs[i:i + 32]).cpu())               # [b, D, hp, hp]
        return torch.cat(out)                                        # [N, D, hp, hp]

    Ftr = feat_bank(tr_imgs); Fva = feat_bank(va_imgs)
    D = Ftr.shape[1]; C = cfg["n_classes"]; ign = cfg["ignore"]
    print(f"{tag}/{dataset} feats {tuple(Ftr.shape)} {time.time()-t0:.0f}s", flush=True)

    head = nn.Conv2d(D, C, 1).to("cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    Ftr = Ftr.to("cuda"); tr_masks = tr_masks.to("cuda")
    N = Ftr.shape[0]; bs = 64
    for ep in range(epochs):
        perm = torch.randperm(N, device="cuda")
        tot = 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            logits = head(Ftr[idx].float())                          # [b, C, hp, hp]
            logits = F.interpolate(logits, size=(EVAL_RES, EVAL_RES), mode="bilinear",
                                   align_corners=False)              # [b, C, R, R]
            loss = F.cross_entropy(logits, tr_masks[idx], ignore_index=ign)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"{tag}/{dataset} ep{ep} loss {tot/(N//bs+1):.3f} {time.time()-t0:.0f}s", flush=True)

    # eval mIoU
    head.eval()
    Fva = Fva.to("cuda"); va_masks = va_masks.to("cuda")
    inter = torch.zeros(C, device="cuda"); union = torch.zeros(C, device="cuda")
    with torch.no_grad():
        for i in range(0, Fva.shape[0], 64):
            lg = head(Fva[i:i + 64].float())                         # [b, C, hp, hp]
            lg = F.interpolate(lg, size=(EVAL_RES, EVAL_RES), mode="bilinear",
                               align_corners=False)
            pred = lg.argmax(1)                                      # [b, R, R]
            gt = va_masks[i:i + 64]
            valid = gt != ign
            for c in range(C):
                if c == ign:
                    continue
                pc = (pred == c) & valid; gc = (gt == c) & valid
                inter[c] += (pc & gc).sum(); union[c] += (pc | gc).sum()
    present = union > 0
    iou = (inter[present] / union[present].clamp(min=1))
    miou = float(iou.mean())
    out = {"dataset": dataset, "tag": tag, "model": model_id, "grid": f"{hp}x{hp}",
           "feat_dim": int(D), "n_train": len(tr_imgs), "n_val": len(va_imgs),
           "n_classes_present": int(present.sum()), "mIoU": round(miou, 4),
           "runtime_s": round(time.time() - t0, 1)}
    if save_tag:                              # persist the shipped head + config
        os.makedirs("/vol/fusion_perception", exist_ok=True)
        sd = {k: v.half().cpu() for k, v in head.state_dict().items()}
        cfg_out = {"backbone": model_id, "patch": int(patch), "img_res": IMG, "eval_res": EVAL_RES,
                   "n_classes": int(C), "ignore_index": int(ign), "feat_dim": int(D),
                   "head": "Conv2d(feat_dim, n_classes, 1)", "dataset": dataset,
                   "imagenet_norm": True, "mIoU": round(miou, 4)}
        torch.save({"head": sd, "config": cfg_out, "result": out},
                   f"/vol/fusion_perception/seg_{save_tag}.pt")
        volume.commit()
        print(f"SAVED seg_{save_tag}.pt", flush=True)
    print("SEG_RESULT:", json.dumps(out), flush=True)
    return out


@app.function(image=img, volumes={"/vol": volume}, secrets=[hf_secret],
              cpu=1.0, memory=8192, timeout=6 * 3600, env={"HF_HOME": "/vol/hf"})
def seg_orchestrate(dataset: str = "ade20k", n_train: int = 2000, n_val: int = 500) -> dict:
    import json
    r2 = seg_probe.remote(dataset=dataset, model_id=DINOV2, tag="dinov2",
                          n_train=n_train, n_val=n_val)
    r3 = seg_probe.remote(dataset=dataset, model_id=DINOV3, tag="dinov3",
                          n_train=n_train, n_val=n_val)
    out = {"dataset": dataset, "dinov2": r2, "dinov3": r3}
    print("SEG_ORCH:", json.dumps(out, default=str), flush=True)
    return out


@app.function(image=img, volumes={"/vol": volume}, secrets=[hf_secret],
              cpu=1.0, memory=8192, timeout=6 * 3600, env={"HF_HOME": "/vol/hf"})
def build_seg_heads(n_train: int = 6000, n_val: int = 800) -> dict:
    """Train + SAVE the shipped DINOv2 (open backbone) segmentation heads: general + driving."""
    import json
    g = seg_probe.remote(dataset="ade20k", model_id=DINOV2, tag="dinov2",
                         n_train=n_train, n_val=n_val, epochs=40, save_tag="ade20k")
    d = seg_probe.remote(dataset="cityscapes", model_id=DINOV2, tag="dinov2",
                         n_train=n_train, n_val=n_val, epochs=40, save_tag="cityscapes")
    out = {"ade20k": g, "cityscapes": d}
    print("BUILD_SEG:", json.dumps(out, default=str), flush=True)
    return out


@app.local_entrypoint()
def main(action: str = "smoke", dataset: str = "ade20k"):
    import json

    def show(x): print("RESULT:", json.dumps(x, indent=1, default=str))
    if action == "smoke":
        show(seg_probe.remote(dataset=dataset, model_id=DINOV3, tag="dinov3",
                              n_train=120, n_val=60, epochs=8))
    elif action == "smoke_save":                  # tiny DINOv2 run that exercises the save path
        show(seg_probe.remote(dataset=dataset, model_id=DINOV2, tag="dinov2",
                              n_train=120, n_val=60, epochs=8, save_tag=f"{dataset}_smoke"))
    elif action == "run":
        show(seg_orchestrate.remote(dataset=dataset))
    elif action == "build":
        show(build_seg_heads.remote())
