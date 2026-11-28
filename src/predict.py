"""Load the trained model and predict on a single image.

Usage:  python -m src.predict path/to/leaf.jpg
"""

import sys
from pathlib import Path

import torch
from PIL import Image

from src.data import eval_transform
from src.model import build_model

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "plant_disease_model.pt"


def load(path=MODEL_PATH):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["arch"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["class_names"]


def prepare(img: Image.Image) -> torch.Tensor:
    return eval_transform()(img.convert("RGB")).unsqueeze(0)


@torch.no_grad()
def top_k(model, names, img: Image.Image, k: int = 3):
    probs = model(prepare(img)).softmax(1)[0]
    p, i = probs.topk(k)
    return [(names[j], float(q)) for q, j in zip(p, i)]


if __name__ == "__main__":
    model, names = load()
    for name, p in top_k(model, names, Image.open(sys.argv[1])):
        print(f"{p:6.1%}  {name}")
