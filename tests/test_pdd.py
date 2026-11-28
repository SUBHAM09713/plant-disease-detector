"""Fast checks on tiny fake data: no download, no GPU, no pretrained weights."""

import numpy as np
import pytest
import torch
from datasets import ClassLabel, Dataset, DatasetDict, Features, Image as HFImage
from PIL import Image

from src.data import find_columns, make_loaders, pretty_name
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
