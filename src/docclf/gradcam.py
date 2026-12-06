"""Grad-CAM: which regions of the page drove the prediction (explainability for the CNNs).

Grad-CAM weights the last convolutional feature maps by the gradient of the class score, giving a coarse heat
map (7x7 for ResNet-50 at 224 px) that is upsampled and overlaid on the page.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from .models import gradcam_target_layers


def gradcam_overlay(model: nn.Module, model_name: str, x: torch.Tensor, base: Image.Image,
                    target: int | None = None) -> Image.Image:
    """Heat-map overlay for one input.

    x:      the model input, shape (1, 3, H, W), on the model's device
    base:   the page to draw on (any size/mode); the result has `base.size` and mode RGB
    target: class index to explain; None explains the predicted class
    """
    model.eval()
    targets = None if target is None else [ClassifierOutputTarget(int(target))]
    with GradCAM(model=model, target_layers=gradcam_target_layers(model, model_name)) as cam:
        heat = cam(input_tensor=x, targets=targets)[0]                      # (H, W), values in [0, 1]
    # The model saw a squashed 224x224 page, so stretching the map back to the page size realigns it.
    heat = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize(base.size, Image.BILINEAR),
                      dtype=np.float32) / 255.0
    rgb = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    return Image.fromarray(show_cam_on_image(rgb, heat, use_rgb=True, image_weight=0.6))
