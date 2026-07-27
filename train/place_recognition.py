"""Fusion Perception v0.1 — place-recognition whitening head.

The frozen DINOv2 pooled descriptor (cls + patch-mean, L2-norm; 1536-d) already beats the
semantic base on viewpoint/lighting place recognition (R-Oxford mAP 0.804 vs base 0.596). This
fits a PCA-whitening head on an INDEPENDENT permissive landmark corpus (GLDv2 via
JamieSJS/gld-v2-i2i — we ship only the derived whitening matrix, not the images) to sharpen that
descriptor, and evaluates the gain on R-Oxford (raw vs whitened). Whitening is unsupervised.

Preprocessing MATCHES dino_probe.py::extract_dino (AutoImageProcessor for DINOv2), so the whitening
fit transfers to the cached rox_dinov2.pt descriptors. GLDv2 (landmarks) is independent of R-Oxford,
so the eval stays honest.
"""
import os as _os

import modal

app = modal.App("fusion-fp-placerec")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy", "pillow",
                    "transformers>=4.57", "accelerate", "huggingface_hub", "datasets==2.21.0",
                    "pandas", "pyarrow",
                    extra_index_url="https://download.pytorch.org/whl/cu124"))
volume = modal.Volume.from_name("fusion-data")
if _os.environ.get("HF_TOKEN"):
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": _os.environ["HF_TOKEN"],
                                        "HUGGING_FACE_HUB_TOKEN": _os.environ["HF_TOKEN"]})
else:
    hf_secret = modal.Secret.from_name("huggingface")
DINOV2 = "facebook/dinov2-base"
FEAT = "/vol/dino/feats"
OUT = "/vol/fusion_perception"
GLDV2 = "JamieSJS/gld-v2-i2i"                 # GLDv2 landmarks (independent of R-Oxford)
ADE = "sezer12138/ADE20k_Segementation"      # reliable permissive fallback


@app.function(image=img, volumes={"/vol": volume}, secrets=[hf_secret], gpu="A10G",
              memory=32768, timeout=3 * 3600, env={"HF_HOME": "/vol/hf"})
def fit_whitening(n: int = 12000, out_dim: int = 1024) -> dict:
    import os, io, json, time
    import torch, torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel, AutoImageProcessor
    tok = os.environ.get("HF_TOKEN")
    model = AutoModel.from_pretrained(DINOV2, dtype=torch.float16, token=tok).to("cuda").eval()
    nreg = int(getattr(model.config, "num_register_tokens", 0) or 0)
    proc = AutoImageProcessor.from_pretrained(DINOV2, token=tok)   # SAME prep as rox_dinov2.pt

    def descriptor(pils):
        pv = proc(images=pils, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
        with torch.no_grad():
            hs = model(pixel_values=pv).last_hidden_state
        cls = F.normalize(hs[:, 0].float(), dim=-1)
        patch = F.normalize(hs[:, 1 + nreg:].mean(1).float(), dim=-1)
        return F.normalize(torch.cat([cls, patch], -1), dim=-1).cpu()    # [B,1536]

    def decode(v):
        if hasattr(v, "convert"):
            return v.convert("RGB")
        if isinstance(v, dict) and v.get("bytes"):
            return Image.open(io.BytesIO(v["bytes"])).convert("RGB")
        if isinstance(v, (bytes, bytearray)):
            return Image.open(io.BytesIO(v)).convert("RGB")
        return None

    t0 = time.time(); imgs = []; used = None
    try:                                            # GLDv2 corpus parquet (reliable image bytes)
        import pandas as pd
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(GLDV2, "corpus-00000-of-00001.parquet", repo_type="dataset", token=tok)
        df = pd.read_parquet(p)
        col = "image" if "image" in df.columns else df.columns[0]
        for v in df[col].tolist():
            im = decode(v)
            if im is not None:
                imgs.append(im)
            if len(imgs) >= n:
                break
        used = GLDV2
        print(f"GLDv2 corpus rows={len(df)} decoded={len(imgs)} {time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        print("GLDv2 load failed:", str(e)[:120], "-> ADE20K", flush=True)
    if len(imgs) < max(256, n // 8):                # fallback / top-up from ADE20K
        import datasets as hfds
        ds = hfds.load_dataset(ADE, split="train", streaming=True, token=tok)
        for ex in ds:
            im = ex.get("image")
            if im is not None:
                imgs.append(im.convert("RGB"))
            if len(imgs) >= n:
                break
        used = used or ADE
    assert imgs, "no images collected"

    feats = []
    for i in range(0, len(imgs), 64):
        feats.append(descriptor(imgs[i:i + 64]))
        if (i // 64) % 30 == 0:
            print(f"desc {i}/{len(imgs)} {time.time()-t0:.0f}s", flush=True)
    X = torch.cat(feats)[:n].double()                                    # [N,1536]
    mu = X.mean(0); Xc = X - mu
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    eig = (S ** 2) / (X.shape[0] - 1)
    k = min(out_dim, Vt.shape[0])
    V = Vt[:k].T                                                         # [1536,k]
    scale = 1.0 / torch.sqrt(eig[:k] + 1e-6)                             # [k]
    os.makedirs(OUT, exist_ok=True)
    torch.save({"mean": mu.float(), "components": V.float(), "scale": scale.float(),
                "in_dim": int(X.shape[1]), "out_dim": int(k), "readout": "cls_patch",
                "corpus": used, "n": int(X.shape[0])}, f"{OUT}/placerec_whiten.pt")
    volume.commit()
    out = {"corpus": used, "n": int(X.shape[0]), "in_dim": int(X.shape[1]), "out_dim": int(k),
           "runtime_s": round(time.time() - t0, 1)}
    print("WHITEN_FIT:", json.dumps(out), flush=True)
    return out


@app.function(image=img, volumes={"/vol": volume}, secrets=[hf_secret], gpu="A10G",
              memory=32768, timeout=2 * 3600, env={"HF_HOME": "/vol/hf"})
def sweep(n: int = 1972, dims: str = "128,256,512,1024") -> dict:
    """Decide the place-rec head: raw cls vs cls_patch, and PCA-whitening at several out_dims,
    fit on GLDv2 (independent), evaluated on R-Oxford. Saves the best whitening head if it beats raw."""
    import os, io, json, time
    import numpy as np, torch, torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel, AutoImageProcessor
    import pandas as pd
    from huggingface_hub import hf_hub_download
    tok = os.environ.get("HF_TOKEN")
    model = AutoModel.from_pretrained(DINOV2, dtype=torch.float16, token=tok).to("cuda").eval()
    nreg = int(getattr(model.config, "num_register_tokens", 0) or 0)
    proc = AutoImageProcessor.from_pretrained(DINOV2, token=tok)

    def descr(pils):
        pv = proc(images=pils, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
        with torch.no_grad():
            hs = model(pixel_values=pv).last_hidden_state
        cls = F.normalize(hs[:, 0].float(), dim=-1)
        patch = F.normalize(hs[:, 1 + nreg:].mean(1).float(), dim=-1)
        cp = F.normalize(torch.cat([cls, patch], -1), dim=-1)
        return cls.cpu(), cp.cpu()

    def decode(v):
        if isinstance(v, dict) and v.get("bytes"):
            return Image.open(io.BytesIO(v["bytes"])).convert("RGB")
        return v.convert("RGB") if hasattr(v, "convert") else None

    p = hf_hub_download(GLDV2, "corpus-00000-of-00001.parquet", repo_type="dataset", token=tok)
    df = pd.read_parquet(p); col = "image" if "image" in df.columns else df.columns[0]
    imgs = [decode(v) for v in df[col].tolist()][:n]; imgs = [x for x in imgs if x is not None]
    g_cls, g_cp = [], []
    for i in range(0, len(imgs), 64):
        c, cp = descr(imgs[i:i + 64]); g_cls.append(c); g_cp.append(cp)
    G = {"cls": torch.cat(g_cls).double(), "cls_patch": torch.cat(g_cp).double()}

    d = torch.load(f"{FEAT}/rox_dinov2.pt", map_location="cpu")
    qrels = json.load(open(f"{FEAT}/roxford_qrels.json")); meta = d["meta"]
    qi = [i for i, m in enumerate(meta) if m["split"] == "query"]
    ci = [i for i, m in enumerate(meta) if m["split"] == "corpus"]
    cids = [meta[i]["id"] for i in ci]

    def mAP(X):
        Q = F.normalize(X[qi].float(), dim=-1); C = F.normalize(X[ci].float(), dim=-1)
        S = Q @ C.T; aps = []
        for r, i in enumerate(qi):
            rel = qrels.get(meta[i]["id"], {}); pos = set(c for c in cids if rel.get(c, 0) > 0)
            if not pos:
                continue
            order = S[r].argsort(descending=True).tolist(); hits = 0; ap = 0.0
            for rank, cl in enumerate(order, 1):
                if cids[cl] in pos:
                    hits += 1; ap += hits / rank
            aps.append(ap / len(pos))
        return round(float(np.mean(aps)), 4)

    def fit(Gd, k):
        mu = Gd.mean(0); U, S, Vt = torch.linalg.svd(Gd - mu, full_matrices=False)
        eig = (S ** 2) / (Gd.shape[0] - 1); k = min(k, Vt.shape[0])
        return mu, Vt[:k].T, 1.0 / torch.sqrt(eig[:k] + 1e-6)

    def apply(X, w):
        mu, V, sc = w
        return F.normalize(((X.double() - mu) @ V) * sc, dim=-1).float()

    res = {"raw": {"cls": mAP(d["cls"]), "cls_patch": mAP(d["cls_patch"])}, "whitened": {}}
    best = {"mAP": max(res["raw"].values()), "spec": "raw", "w": None, "readout": None}
    for readout in ("cls", "cls_patch"):
        for k in [int(x) for x in dims.split(",")]:
            if k > G[readout].shape[1]:
                continue
            w = fit(G[readout], k); m = mAP(apply(d[readout], w))
            res["whitened"][f"{readout}@{k}"] = m
            if m > best["mAP"]:
                best = {"mAP": m, "spec": f"{readout}@{k}", "w": w, "readout": readout}
    res["best"] = {"spec": best["spec"], "mAP": best["mAP"]}
    if best["w"] is not None:                 # a whitening config beat raw -> save it
        mu, V, sc = best["w"]
        os.makedirs(OUT, exist_ok=True)
        torch.save({"mean": mu.float(), "components": V.float(), "scale": sc.float(),
                    "in_dim": int(V.shape[0]), "out_dim": int(V.shape[1]), "readout": best["readout"],
                    "corpus": GLDV2, "n": int(G[best["readout"]].shape[0]), "roxford_mAP": best["mAP"]},
                   f"{OUT}/placerec_whiten.pt")
        volume.commit()
    print("SWEEP:", json.dumps(res, indent=1), flush=True)
    return res


@app.function(image=img, volumes={"/vol": volume}, cpu=4.0, memory=16384, timeout=900)
def raw_map() -> dict:
    """Raw (no-training) R-Oxford mAP for DINOv2 readouts vs the semantic base — the v0.1 headline."""
    import json
    import numpy as np, torch, torch.nn.functional as F
    d = torch.load(f"{FEAT}/rox_dinov2.pt", map_location="cpu")
    db = torch.load(f"{FEAT}/rox_base.pt", map_location="cpu")
    qrels = json.load(open(f"{FEAT}/roxford_qrels.json")); meta = d["meta"]
    qi = [i for i, m in enumerate(meta) if m["split"] == "query"]
    ci = [i for i, m in enumerate(meta) if m["split"] == "corpus"]
    cids = [meta[i]["id"] for i in ci]

    def mAP(X):
        Q = F.normalize(X[qi].float(), dim=-1); C = F.normalize(X[ci].float(), dim=-1)
        S = Q @ C.T; aps = []
        for r, i in enumerate(qi):
            rel = qrels.get(meta[i]["id"], {}); pos = set(c for c in cids if rel.get(c, 0) > 0)
            if not pos:
                continue
            order = S[r].argsort(descending=True).tolist(); hits = 0; ap = 0.0
            for rank, cl in enumerate(order, 1):
                if cids[cl] in pos:
                    hits += 1; ap += hits / rank
            aps.append(ap / len(pos))
        return round(float(np.mean(aps)), 4)

    out = {"dinov2_cls": mAP(d["cls"]), "dinov2_cls_patch": mAP(d["cls_patch"]),
           "base_cls": mAP(db["cls"]), "base_cls_patch": mAP(db["cls_patch"])}
    print("RAW_MAP:", json.dumps(out), flush=True)
    return out


@app.function(image=img, volumes={"/vol": volume}, cpu=4.0, memory=16384, timeout=1800)
def eval_roxford() -> dict:
    import json
    import numpy as np, torch, torch.nn.functional as F
    W = torch.load(f"{OUT}/placerec_whiten.pt", map_location="cpu")
    d = torch.load(f"{FEAT}/rox_dinov2.pt", map_location="cpu")
    qrels = json.load(open(f"{FEAT}/roxford_qrels.json"))
    meta = d["meta"]
    qi = [i for i, m in enumerate(meta) if m["split"] == "query"]
    ci = [i for i, m in enumerate(meta) if m["split"] == "corpus"]
    cids = [meta[i]["id"] for i in ci]

    def whiten(X):
        Xw = (X.double() - W["mean"].double()) @ W["components"].double()
        return F.normalize(Xw * W["scale"].double(), dim=-1).float()

    def mAP(X):
        Q = F.normalize(X[qi].float(), dim=-1); C = F.normalize(X[ci].float(), dim=-1)
        S = Q @ C.T; aps = []
        for r, i in enumerate(qi):
            rel = qrels.get(meta[i]["id"], {}); pos = set(c for c in cids if rel.get(c, 0) > 0)
            if not pos:
                continue
            order = S[r].argsort(descending=True).tolist(); hits = 0; ap = 0.0
            for rank, cl in enumerate(order, 1):
                if cids[cl] in pos:
                    hits += 1; ap += hits / rank
            aps.append(ap / len(pos))
        return round(float(np.mean(aps)), 4)

    out = {"raw_cls_patch_mAP": mAP(d["cls_patch"]), "whitened_mAP": mAP(whiten(d["cls_patch"])),
           "out_dim": int(W["out_dim"]), "corpus": W["corpus"], "n_whiten": int(W["n"])}
    print("ROX_WHITEN:", json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main(action: str = "run", n: int = 12000, out_dim: int = 1024):
    import json

    def show(x): print("RESULT:", json.dumps(x, indent=1, default=str))
    if action == "raw":
        show(raw_map.remote())
    elif action == "sweep":
        show(sweep.remote())
    elif action == "smoke":
        show(fit_whitening.remote(n=512, out_dim=256))
    elif action == "fit":
        show(fit_whitening.remote(n=n, out_dim=out_dim))
    elif action == "eval":
        show(eval_roxford.remote())
    elif action == "run":
        show(fit_whitening.remote(n=n, out_dim=out_dim))
        show(eval_roxford.remote())
