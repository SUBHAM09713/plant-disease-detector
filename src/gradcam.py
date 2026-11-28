"""Grad-CAM: a heatmap of which parts of the image drove the prediction.

Idea (Selvaraju et al., 2017): take the feature maps of the last conv block,
weight each map by how much the predicted class score depends on it
(the average gradient), add them up, keep the positive part.
If the heatmap lights up the diseased spots, the model is looking at the
right thing. If it lights up the background, something is wrong.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.model import last_conv_block


def gradcam(model, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
    """x: one image tensor [1, 3, H, W]. Returns a heatmap [H, W] in 0..1."""
    acts, grads = {}, {}
    layer = last_conv_block(model)
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        model.eval()
        x = x.clone().requires_grad_(True)
        logits = model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        model.zero_grad()
        logits[0, class_idx].backward()
        weights = grads["g"].mean(dim=(2, 3), keepdim=True)        # [1, C, 1, 1]
        cam = F.relu((weights * acts["a"]).sum(1, keepdim=True))   # [1, 1, h, w]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().double().numpy()
        cam -= cam.min()
        return (cam / cam.max() if cam.max() > 0 else cam).astype(np.float32)
    finally:
        h1.remove()
        h2.remove()


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a red-yellow heatmap over the image."""
    import matplotlib
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(img.size)
    return Image.blend(img.convert("RGB"), heat, alpha)
