"""Fusion Perception quickstart. Weights download from the HF model repo."""
from PIL import Image
from fusion_perception import FusionPerception

fp = FusionPerception.from_pretrained("EximiusLabs/fusion-perception-1-preview", device="cpu")
img = Image.open("frame.jpg")

print("place descriptor:", tuple(fp.embed_place(img).shape))          # [768] re-localization
print("shared-space embedding:", tuple(fp.embed_shared(img).shape))   # [2048] language-searchable
print("segmentation:", fp.segment(img, domain="driving").shape)       # per-pixel class ids
