"""Fast checks on tiny fake data: no download, no GPU, no pretrained weights."""

import numpy as np
import pytest
import torch
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image as HFImage
from PIL import Image

from src.data import build_dataset, find_columns, make_loaders, pretty_name
from src.gradcam import gradcam, overlay
from src.model import ARCHS, build_model, set_backbone_trainable

NAMES = ["Tomato___healthy", "Tomato___Late_blight", "Corn_(maize)___Common_rust_"]


def fake_dataset(n=24):
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)) for _ in range(n)]
    feats = Features({"image": HFImage(), "label": ClassLabel(names=NAMES)})
    make = lambda k: Dataset.from_dict({"image": imgs[:k], "label": [i % 3 for i in range(k)]},
                                       features=feats)
    return DatasetDict(train=make(n), test=make(9))


def test_pretty_name():
    assert pretty_name("Tomato___Late_blight") == "Tomato - Late blight"
    assert pretty_name("Pepper,_bell___healthy") == "Pepper bell - healthy"


def test_loaders_give_normalised_224_batches():
    ds = fake_dataset()
    assert find_columns(ds["train"]) == ("image", "label")
    train_dl, val_dl, test_dl, names = make_loaders(ds, batch_size=4, val_fraction=0.25, num_workers=0)
    x, y = next(iter(train_dl))
    assert x.shape == (4, 3, 224, 224) and y.dtype == torch.int64
    assert names == NAMES
    assert len(test_dl.dataset) == 9


def test_build_dataset_from_split_files(tmp_path):
    """Folder name = label; classes sorted; images read lazily from disk."""
    paths = {"train": [], "test": []}
    for split, n in (("train", 3), ("test", 1)):
        for cls in ("Tomato___healthy", "Apple___Black_rot"):
            for i in range(n):
                rel = f"raw/color/{cls}/{split}_{i}.JPG"
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), (i * 40, 90, 10)).save(tmp_path / rel)
                paths[split].append(rel)
    ds = build_dataset(tmp_path, paths)
    assert (len(ds["train"]), len(ds["test"])) == (6, 2)
    names = ds["train"].features["label"].names
    assert names == ["Apple___Black_rot", "Tomato___healthy"]
    row = ds["train"][0]
    assert names[row["label"]] == "Tomato___healthy" and row["image"].size == (32, 32)


@pytest.mark.parametrize("arch", ARCHS)
def test_models_output_right_shape_and_freeze(arch):
    m = build_model(arch, 38, pretrained=False)
    assert m(torch.randn(2, 3, 224, 224)).shape == (2, 38)
    set_backbone_trainable(m, False)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert 0 < trainable < sum(p.numel() for p in m.parameters()) / 2


def test_gradcam_heatmap():
    m = build_model("resnet18", 3, pretrained=False)
    cam = gradcam(m, torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1
    out = overlay(Image.new("RGB", (224, 224)), cam)
    assert out.size == (224, 224)
