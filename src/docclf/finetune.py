"""Fine-tuning a synthetic-trained model on the group's Cambodian photos, so that it actually adapts.

The first few-shot attempt (notebook 04, section 5) barely moved the weights: ~45 photos per fold, batch 16,
lr 1e-5, 5 epochs = about 15 weight updates, and its training loss ended above chance (ln 8 ~ 2.08). This recipe
fixes the three things that held it back:

1. **Enough updates.** Each epoch draws a fixed number of batches (`steps_per_epoch`), so training length does not
   depend on how few photos a fold has. The default is 10 x 40 = 400 updates, at a learning rate 10x higher.
2. **Class balance.** 117 of 184 photos are invoices. Sampling is weighted so that every Cambodian class present
   gets the same share of each batch, and a model cannot win by predicting the majority class.
3. **Keep what the synthetic model knew.** Half of each batch (`cam_frac`) is drawn from a fixed per-class sample
   of sinabis *training* pages. The model keeps seeing the eight classes' clean layouts while it learns what real
   Cambodian photos look like, instead of forgetting them.

Training and checkpointing reuse `train.train_model` (AdamW, cosine schedule, AMP, resume from `last.pt` after a
Colab disconnect). With no validation set the final epoch's weights are saved as `best.pt`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from .config import CLASS_TO_IDX, SEED
from .data import DocImageDataset
from .models import MODEL_NORM, build_model
from .train import TrainConfig, load_best, train_model
from .transforms import build_transform


class ImageListDataset(Dataset):
    """In-memory PIL pages + class indices, with the (augmenting) transform applied on each access."""

    def __init__(self, images: list[Image.Image], labels: list[int], transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


@dataclass
class FinetuneConfig:
    recipe_id: str = "r1"        # names the output folder; a revised recipe gets a new id (e.g. "r2")
    lr: float = 1e-4
    epochs: int = 10
    steps_per_epoch: int = 40    # batches drawn per epoch, whatever the number of photos
    batch_size: int = 16
    cam_frac: float = 0.5        # share of each batch drawn from the Cambodian photos (the rest: synthetic)
    syn_per_class: int = 150     # sinabis train-split pages per class mixed in
    seed: int = SEED


# The recipe of each model, fixed before seeing any fold's scores. DiT (a transformer) is fine-tuned more gently.
RECIPES: dict[str, FinetuneConfig] = {
    "resnet50": FinetuneConfig("r1", lr=1e-4),
    "dit_base": FinetuneConfig("r1", lr=3e-5),
}


def _class_balanced(labels: Sequence[int], total: float) -> np.ndarray:
    """Weights summing to `total`, split equally across the classes present, then equally within a class."""
    labels = np.asarray(labels)
    w = np.zeros(len(labels))
    classes = np.unique(labels)
    for c in classes:
        mask = labels == c
        w[mask] = total / (len(classes) * mask.sum())
    return w


def mixed_sample_weights(cam_labels: Sequence[int], syn_labels: Sequence[int], cam_frac: float) -> np.ndarray:
    """One sampling weight per item, Cambodian items first, then synthetic ones.

    The Cambodian items share `cam_frac` of the total weight and the synthetic ones `1 - cam_frac`, each split
    equally across their classes. With no synthetic items, the Cambodian items get all of it.
    """
    if len(syn_labels) == 0:
        return _class_balanced(cam_labels, 1.0)
    return np.concatenate([_class_balanced(cam_labels, cam_frac), _class_balanced(syn_labels, 1.0 - cam_frac)])


def finetune_model(model_name: str, init_run_dir: Path, cam_images: list[Image.Image], cam_labels: list[str],
                   syn_index: pd.DataFrame | None, syn_root: Path | None, cfg: FinetuneConfig, out_dir: Path,
                   device) -> nn.Module:
    """Fine-tune the weights in `init_run_dir/best.pt` on Cambodian photos (+ synthetic pages) and return the model.

    cam_images/cam_labels: the preprocessed photos and their class names.
    syn_index:             the sinabis index (columns path, label, split; paths relative to `syn_root`), or None
                           to train on Cambodian photos only.
    out_dir:               receives best.pt (final weights), last.pt and history.json; a rerun resumes from it.
    """
    norm = MODEL_NORM[model_name]
    tf = build_transform("photo", train=True, norm=norm)
    model = load_best(build_model(model_name, pretrained=False), Path(init_run_dir))

    cam_y = [CLASS_TO_IDX[c] for c in cam_labels]
    parts: list[Dataset] = [ImageListDataset(list(cam_images), cam_y, tf)]
    syn_y: list[int] = []
    if syn_index is not None and cfg.syn_per_class > 0:
        train = syn_index[syn_index["split"] == "train"]
        syn = (train.sample(frac=1, random_state=cfg.seed)          # seeded shuffle, then the first n per class
               .groupby("label").head(cfg.syn_per_class).reset_index(drop=True))
        parts.append(DocImageDataset(syn, Path(syn_root), tf))
        syn_y = [CLASS_TO_IDX[c] for c in syn["label"]]

    weights = mixed_sample_weights(cam_y, syn_y, cfg.cam_frac)
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=cfg.steps_per_epoch * cfg.batch_size, replacement=True,
                                    generator=torch.Generator().manual_seed(cfg.seed))
    loader = DataLoader(ConcatDataset(parts), batch_size=cfg.batch_size, sampler=sampler,
                        num_workers=2 if torch.cuda.is_available() else 0)
    train_model(model, loader, None, TrainConfig(epochs=cfg.epochs, lr=cfg.lr, seed=cfg.seed), Path(out_dir), device)
    return model.eval()
