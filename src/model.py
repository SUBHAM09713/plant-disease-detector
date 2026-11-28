"""Transfer learning: start from a network pre-trained on ImageNet and
replace its last layer with a new one for our 38 classes."""

import torch.nn as nn
from torchvision import models

ARCHS = ("efficientnet_b0", "mobilenet_v3_large", "resnet18")


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=weights)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "resnet18":
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"unknown arch {arch}, choose from {ARCHS}")
    return m


def head(m: nn.Module) -> nn.Module:
    return m.fc if hasattr(m, "fc") else m.classifier


def set_backbone_trainable(m: nn.Module, trainable: bool) -> None:
    """Phase 1: freeze everything except the new head (fast, stable).
    Phase 2: unfreeze all layers and fine-tune with a small learning rate."""
    for p in m.parameters():
        p.requires_grad = trainable
    for p in head(m).parameters():
        p.requires_grad = True


def last_conv_block(m: nn.Module) -> nn.Module:
    """The layer Grad-CAM looks at: the last block that still has a spatial map."""
    return m.layer4[-1] if hasattr(m, "layer4") else m.features[-1]
