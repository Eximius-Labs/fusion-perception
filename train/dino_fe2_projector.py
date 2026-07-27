"""Fusion Perception — DINO -> Fusion-Embedding-2 projector probe.

Trains a small projector mapping frozen DINOv2 CLS (768-d) into the frozen FE2
(Qwen3-VL-Embedding-2B) text space (2048-d) via InfoNCE on image-caption pairs (Flickr30k), so
DINO's geometric image features become language-searchable in the shared multimodal space.

Decisive question: does projecting DINO into the semantic text space PRESERVE its place-recognition
edge? Eval = R-Oxford mAP of the projected features vs raw DINO CLS (0.804) and the semantic base
(0.596). If projected mAP stays >> base, we have a language-searchable geometric embedding that beats
the base's image path at place recognition — the differentiated, stack-unique contribution.
Optional `geo_w` adds a similarity-distillation term to protect the geometry.
"""
import os as _os

import modal

app = modal.App("fusion-fp-dino2fe2")
img = (modal.Image.debian_slim(python_version="3.11")
       .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy", "pillow",
                    "transformers>=4.57", "accelerate", "huggingface_hub", "datasets==2.21.0",
                    extra_index_url="https://download.pytorch.org/whl/cu124"))
volume = modal.Volume.from_name("fusion-data")
if _os.environ.get("HF_TOKEN"):
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": _os.environ["HF_TOKEN"],
                                        "HUGGING_FACE_HUB_TOKEN": _os.environ["HF_TOKEN"]})
else:
    hf_secret = modal.Secret.from_name("huggingface")
DINOV2 = "facebook/dinov2-base"
BASE = "Qwen/Qwen3-VL-Embedding-2B"
FEAT = "/vol/dino/feats"
OUT = "/vol/fusion_perception"
FLICKR = "nlphuji/flickr30k"


@app.function(image=img, volumes={"/vol": volume}, secrets=[hf_secret], gpu="A100-80GB",
              memory=65536, timeout=3 * 3600, env={"HF_HOME": "/vol/hf"})
def run(n_train: int = 6000, n_eval: int = 1000, steps: int = 4000, geo_w: float = 0.0,
        out_dim_note: str = "") -> dict:
    import os, json, time
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from transformers import AutoModel, AutoImageProcessor, AutoTokenizer
    import datasets as hfds
    dev = "cuda"; tok_env = os.environ.get("HF_TOKEN"); t0 = time.time()

    # frozen DINOv2 (image) + frozen FE2 base (text)
    dino = AutoModel.from_pretrained(DINOV2, dtype=torch.float16, token=tok_env).to(dev).eval()
    nreg = int(getattr(dino.config, "num_register_tokens", 0) or 0)
    proc = AutoImageProcessor.from_pretrained(DINOV2, token=tok_env)
    base = AutoModel.from_pretrained(BASE, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    btok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)

    def dino_cls(pils):
        pv = proc(images=pils, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
        with torch.no_grad():
            return F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), dim=-1).cpu()

    def tmpl(t):
        return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n")

    def text_emb(strs):
        out = []
        with torch.no_grad():
            for s in strs:
                e = btok(tmpl(s), return_tensors="pt", truncation=True, max_length=64).to(dev)
                h = base(**e).last_hidden_state
                idx = int(e["attention_mask"].sum().item()) - 1
                out.append(F.normalize(h[0, idx].float(), dim=-1).cpu())
        return torch.stack(out)

    # stream Flickr30k -> (dino cls, first-caption text emb); hold last n_eval with all captions
    ds = hfds.load_dataset(FLICKR, split="test", streaming=True, token=tok_env)
    D_tr, T_tr = [], []
    ev_imgs, ev_caps = [], []
    need = n_train + n_eval
    buf_i, buf_c = [], []

    def flush():
        if not buf_i:
            return
        D_tr.append(dino_cls(buf_i)); T_tr.append(text_emb(buf_c))
        buf_i.clear(); buf_c.clear()
    cnt = 0
    for ex in ds:
        im = ex["image"].convert("RGB"); caps = ex["caption"]
        if cnt < n_train:
            buf_i.append(im); buf_c.append(caps[0])
            if len(buf_i) >= 64:
                flush(); print(f"prep {len(D_tr)*64}/{n_train} {time.time()-t0:.0f}s", flush=True)
        else:
            ev_imgs.append(im); ev_caps.append(caps)
        cnt += 1
        if cnt >= need:
            break
    flush()
    Dtr = torch.cat(D_tr).to(dev); Ttr = torch.cat(T_tr).to(dev)
    print(f"prep done train={Dtr.shape[0]} eval={len(ev_imgs)} {time.time()-t0:.0f}s", flush=True)

    # projector (Tremor-style)
    proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 1024), nn.GELU(),
                         nn.Dropout(0.2), nn.Linear(1024, 2048)).to(dev)
    opt = torch.optim.AdamW(proj.parameters(), lr=3e-4, weight_decay=1e-4)
    temp = 0.07; N = Dtr.shape[0]; bs = 256
    dino_sim = (Dtr @ Dtr.T) if geo_w > 0 else None
    for step in range(steps):
        idx = torch.randint(0, N, (bs,), device=dev)
        im = F.normalize(proj(Dtr[idx]), dim=-1); tx = F.normalize(Ttr[idx], dim=-1)
        logits = im @ tx.T / temp
        lab = torch.arange(bs, device=dev)
        loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        if geo_w > 0:                       # preserve DINO's own geometry
            ps = im @ im.T; loss = loss + geo_w * F.mse_loss(ps, dino_sim[idx][:, idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
    proj.eval()

    def project(cls_768):
        with torch.no_grad():
            return F.normalize(proj(torch.as_tensor(cls_768, dtype=torch.float32, device=dev)), dim=-1).cpu()

    # EVAL 1: R-Oxford place-rec of projected DINO vs raw vs base
    d = torch.load(f"{FEAT}/rox_dinov2.pt", map_location="cpu")
    db = torch.load(f"{FEAT}/rox_base.pt", map_location="cpu")
    qrels = json.load(open(f"{FEAT}/roxford_qrels.json")); meta = d["meta"]
    qi = [i for i, m in enumerate(meta) if m["split"] == "query"]
    ci = [i for i, m in enumerate(meta) if m["split"] == "corpus"]
    cids = [meta[i]["id"] for i in ci]

    def mAP(X):
        X = F.normalize(X.float(), dim=-1); Q = X[qi]; C = X[ci]; S = Q @ C.T; aps = []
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

    rox = {"projected_dino": mAP(project(d["cls"])), "raw_dino": mAP(d["cls"]),
           "semantic_base": mAP(db["cls"])}

    # EVAL 2: Flickr30k held text->image retrieval in the FE2 space (does alignment work?)
    EV = min(len(ev_imgs), n_eval)
    ev_dino = torch.cat([dino_cls(ev_imgs[i:i + 64]) for i in range(0, EV, 64)])
    ev_imgproj = project(ev_dino)                                   # [EV,2048]
    ev_txt = text_emb([c[0] for c in ev_caps[:EV]])                 # [EV,2048] first caption
    S = F.normalize(ev_txt, dim=-1) @ F.normalize(ev_imgproj, dim=-1).T
    ranks = S.argsort(dim=1, descending=True)
    gt = torch.arange(EV)[:, None]
    t2i = {f"R@{k}": round(float((ranks[:, :k] == gt).any(1).float().mean()), 4) for k in (1, 5, 10)}

    os.makedirs(OUT, exist_ok=True)
    torch.save({"proj": {k: v.half().cpu() for k, v in proj.state_dict().items()},
                "config": {"in_dim": 768, "out_dim": 2048, "readout": "cls", "geo_w": geo_w,
                           "arch": "LayerNorm(768)->Linear(768,1024)->GELU->Dropout->Linear(1024,2048)",
                           "trained_on": FLICKR, "base": BASE, "backbone": DINOV2},
                "roxford": rox, "flickr_t2i": t2i},
               f"{OUT}/dino2fe2_proj{('_geo' if geo_w>0 else '')}.pt")
    volume.commit()
    out = {"roxford": rox, "flickr_t2i": t2i, "n_train": int(N), "geo_w": geo_w,
           "runtime_s": round(time.time() - t0, 1)}
    print("DINO2FE2:", json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def main(action: str = "run", n_train: int = 6000, steps: int = 4000, geo_w: float = 0.0):
    import json
    if action == "smoke":
        print("RESULT:", json.dumps(run.remote(n_train=256, n_eval=128, steps=200), indent=1, default=str))
    elif action == "run":
        print("RESULT:", json.dumps(run.remote(n_train=n_train, steps=steps, geo_w=geo_w),
                                    indent=1, default=str))
