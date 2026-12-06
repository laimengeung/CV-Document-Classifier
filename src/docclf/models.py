"""The four deep classifiers compared in the project.

| name             | kind                                   | pretrained on                       |
|------------------|----------------------------------------|-------------------------------------|
| simplecnn        | 4 conv blocks, trained from scratch    | nothing                             |
| resnet50         | residual CNN (transfer learning)       | ImageNet (IMAGENET1K_V2)            |
| efficientnet_b0  | compound-scaled CNN (transfer)         | ImageNet (IMAGENET1K_V1)            |
| dit_base         | Document Image Transformer (ViT/BEiT)  | 42M document images (microsoft/dit-base) |

Every model takes a (B, 3, 224, 224) tensor and returns raw logits (B, num_classes).
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models as tvm

from .config import CLASSES

MODEL_NAMES = ("simplecnn", "resnet50", "efficientnet_b0", "dit_base")
MODEL_NORM = {"simplecnn": "imagenet", "resnet50": "imagenet", "efficientnet_b0": "imagenet", "dit_base": "dit"}
DIT_CHECKPOINT = "microsoft/dit-base"


class SimpleCNN(nn.Module):
    """A small CNN trained from scratch: 4 x (Conv3x3 -> BatchNorm -> ReLU -> MaxPool), channels 32/64/128/256,
    then global average pooling, dropout 0.3 and a linear classifier. About 0.4M parameters.

    Each block halves the resolution (224 -> 14 after four blocks) while doubling the channels, so later layers
    see larger regions of the page (receptive field grows), which is what layout recognition needs.
    """

    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in (32, 64, 128, 256):
            blocks.append(nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


class DiTClassifier(nn.Module):
    """Wraps the Hugging Face DiT model so that forward() returns a plain logits tensor like the others."""

    def __init__(self, num_classes: int, pretrained: bool):
        super().__init__()
        from transformers import AutoConfig, AutoModelForImageClassification  # heavy import, only when needed
        if pretrained:
            # microsoft/dit-base is a self-supervised checkpoint without a classifier; a new head with
            # `num_classes` outputs is initialised on top of the pretrained transformer.
            self.net = AutoModelForImageClassification.from_pretrained(
                DIT_CHECKPOINT, num_labels=num_classes, ignore_mismatched_sizes=True)
        else:
            cfg = AutoConfig.from_pretrained(DIT_CHECKPOINT, num_labels=num_classes)
            self.net = AutoModelForImageClassification.from_config(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(pixel_values=x).logits


def build_model(name: str, num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    """Create one of MODEL_NAMES with a fresh `num_classes`-way classification head."""
    if name == "simplecnn":
        return SimpleCNN(num_classes)
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)          # replace the 1000-way ImageNet head
        return m
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if name == "dit_base":
        return DiTClassifier(num_classes, pretrained)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def count_params(model: nn.Module) -> int:
    """Total number of parameters (trainable or not)."""
    return sum(p.numel() for p in model.parameters())


def gradcam_target_layers(model: nn.Module, name: str) -> list[nn.Module]:
    """The convolutional layer whose activations Grad-CAM explains: the last spatial feature map.

    DiT is a transformer without a convolutional feature map, so Grad-CAM is not applied to it.
    """
    if name == "simplecnn":
        return [model.features[-1]]
    if name == "resnet50":
        return [model.layer4[-1]]
    if name == "efficientnet_b0":
        return [model.features[-1]]
    if name == "dit_base":
        raise NotImplementedError("Grad-CAM is only used for the CNNs; DiT is skipped")
    raise ValueError(f"unknown model {name!r}")
