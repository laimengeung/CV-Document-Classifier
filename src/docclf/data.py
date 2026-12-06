"""Image loading and the PyTorch dataset.

Every image in the project, whether a rendered sinabis page or a phone photo, enters through `load_image`, so
EXIF rotation, alpha channels and palette images are handled in one place.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .config import CLASS_TO_IDX


def load_image(path: Path) -> Image.Image:
    """Open an image upright and as 8-bit grayscale (mode "L").

    - Phone photos often store pixels sideways plus an EXIF "Orientation" tag; `exif_transpose` applies that
      tag so the page is upright.
    - Transparent pixels (RGBA, LA, or palette images with transparency) are composited onto white, as a
      document page would be, instead of turning black.
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode == "P":
            # Palette images: expand to RGBA so a transparent palette entry is not lost.
            im = im.convert("RGBA")
        if im.mode in ("RGBA", "LA"):
            white = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white, im.convert("RGBA"))
        return im.convert("L")


class DocImageDataset(Dataset):
    """Images listed in a DataFrame (columns `path`, `label`; `path` relative to `root`).

    Each item is `(tensor, class_index)`. `pre`, if given, is applied to the PIL image first (e.g. the photo
    preprocessing chain), then `transform` turns it into a tensor.
    """

    def __init__(self, df: pd.DataFrame, root: Path, transform: Callable,
                 pre: Callable[[Image.Image], Image.Image] | None = None):
        self.paths = df["path"].tolist()
        self.labels = [CLASS_TO_IDX[label] for label in df["label"]]
        self.root = Path(root)
        self.transform = transform
        self.pre = pre

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = load_image(self.root / self.paths[i])
        if self.pre is not None:
            img = self.pre(img)
        return self.transform(img), self.labels[i]


_EXTRACTED_MARKER = ".extracted"


def ensure_local_dataset(zip_path: Path, dest: Path) -> Path:
    """Unzip the dataset to local disk (fast reads) unless a previous extraction finished. Returns `dest`.

    On Colab, reading thousands of small PNGs from Google Drive is slow, so training reads them from
    `/content/` instead. A marker file is written only *after* every member is extracted, so an extraction
    interrupted by a session restart is detected and redone (index.csv alone does not prove the images exist).
    """
    dest = Path(dest)
    if not (dest / _EXTRACTED_MARKER).exists():
        print(f"extracting {zip_path} -> {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
        (dest / _EXTRACTED_MARKER).write_text(str(zip_path))
    return dest
