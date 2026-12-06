"""Augmentation presets and the image -> tensor pipeline (lecture 4: geometric transforms, brightness/contrast,
lossy compression).

Pipeline for every model:
    augment the PIL page at its stored resolution (512 px long side)
    -> squash-resize to size x size (bilinear)
    -> replicate grayscale to 3 channels (pretrained models expect RGB)
    -> ToTensor -> Normalize

Presets:
- "none":  no augmentation
- "light": small affine transform (rotation, translation, scale, shear) + brightness I+b / contrast a*I
- "photo": simulates a phone photo of a printed page (background, perspective, rotation, shadow, lighting, blur,
           sensor noise, JPEG compression)

No horizontal flips anywhere: a mirrored invoice is not a real document.
"""
from __future__ import annotations

import io
import random
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .config import IMG_SIZE

PRESETS = ("none", "light", "photo")

# Normalisation statistics: ImageNet for torchvision models, (0.5, 0.5) for DiT (as in its image processor).
NORMS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "dit": ((0.5,) * 3, (0.5,) * 3),
}


# ---------------------------------------------------------------------------------------------------------------
# Custom augmentation ops (all work on mode "L" PIL images)
# ---------------------------------------------------------------------------------------------------------------

class PadOnBackground:
    """With probability p, place the page on a larger uniform gray canvas (a table or desk behind the paper).

    The pad on each side is a random 0-`max_frac` of the page size.
    """

    def __init__(self, p: float = 0.5, max_frac: float = 0.15):
        self.p, self.max_frac = p, max_frac

    def __call__(self, img: Image.Image, bg: int) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        left, right = (int(random.uniform(0, self.max_frac) * w) for _ in range(2))
        top, bottom = (int(random.uniform(0, self.max_frac) * h) for _ in range(2))
        canvas = Image.new("L", (w + left + right, h + top + bottom), bg)
        canvas.paste(img, (left, top))
        return canvas


class ShadowGradient:
    """With probability p, darken the page with a linear gradient in a random direction (uneven lighting).

    The darkest edge keeps 50-90 % of its brightness; the opposite edge is unchanged.
    """

    def __init__(self, p: float = 0.5, min_keep: float = 0.5, max_keep: float = 0.9):
        self.p, self.min_keep, self.max_keep = p, min_keep, max_keep

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        a = np.asarray(img, dtype=np.float32)
        h, w = a.shape
        theta = random.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        proj = xx * np.cos(theta) + yy * np.sin(theta)            # position along the light direction
        t = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)   # 0 .. 1
        keep = random.uniform(self.min_keep, self.max_keep)
        a = a * (1.0 - (1.0 - keep) * t)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode="L")


class GaussianNoise:
    """With probability p, add zero-mean Gaussian noise with std up to `max_sigma` (on a 0-1 intensity scale)."""

    def __init__(self, p: float = 0.3, max_sigma: float = 0.04):
        self.p, self.max_sigma = p, max_sigma

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        sigma = random.uniform(0, self.max_sigma) * 255.0
        a = np.asarray(img, dtype=np.float32)
        a = a + np.random.normal(0.0, sigma, a.shape).astype(np.float32)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode="L")


class JpegCompression:
    """With probability p, re-encode as JPEG at quality 30-90 (lossy compression artefacts, lecture 4)."""

    def __init__(self, p: float = 0.5, quality: tuple[int, int] = (30, 90)):
        self.p, self.quality = p, quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("L")


class PhotoAugment:
    """The "photo" preset: turns a clean rendered page into something like a phone photo of it.

    One random background gray (40-200) is drawn per call and used for the padding and for the corners uncovered
    by the perspective warp and rotation, so the "desk" looks consistent.
    """

    def __init__(self):
        self.pad = PadOnBackground(p=0.5, max_frac=0.15)
        self.shadow = ShadowGradient(p=0.5)
        self.jitter = T.ColorJitter(brightness=0.3, contrast=0.3)
        self.blur = T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3)
        self.noise = GaussianNoise(p=0.3, max_sigma=0.04)
        self.jpeg = JpegCompression(p=0.5, quality=(30, 90))

    def __call__(self, img: Image.Image) -> Image.Image:
        bg = random.randint(40, 200)
        img = self.pad(img, bg)
        img = T.RandomPerspective(distortion_scale=0.2, p=0.7, fill=bg)(img)
        img = T.RandomRotation(degrees=10, fill=bg)(img)
        img = self.shadow(img)
        img = self.jitter(img)
        img = self.blur(img)
        img = self.noise(img)
        return self.jpeg(img)


# ---------------------------------------------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------------------------------------------

def _augmentation(preset: str) -> Callable[[Image.Image], Image.Image] | None:
    """The PIL-level augmentation of a preset, or None for "none"."""
    if preset == "none":
        return None
    if preset == "light":
        return T.Compose([
            T.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05), shear=3, fill=255),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ])
    if preset == "photo":
        return PhotoAugment()
    raise ValueError(f"unknown augmentation preset {preset!r}; expected one of {PRESETS}")


def build_transform(preset: str, train: bool, norm: str = "imagenet",
                    size: int = IMG_SIZE) -> Callable[[Image.Image], torch.Tensor]:
    """PIL page -> normalised (3, size, size) tensor.

    `train=False` gives the evaluation transform (no augmentation, same resize and normalisation). The preset is
    validated in both cases, so a typo fails early.
    """
    aug = _augmentation(preset)   # raises ValueError for an unknown preset
    mean, std = NORMS[norm]
    steps: list[Callable] = []
    if train and aug is not None:
        steps.append(aug)
    steps += [
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),  # squash, no crop
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean, std),
    ]
    return T.Compose(steps)
