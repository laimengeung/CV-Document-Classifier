"""Project-wide constants and paths.

Everything that must be identical across notebooks lives here: the class list (its order defines the label
indices), the random seed, image sizes, and where generated files go.
"""
from __future__ import annotations

import os
from pathlib import Path

# The 8 document types, in a fixed order: a class's index is its position in this list.
CLASSES = [
    "invoice",
    "receipt",
    "utility_bill",
    "bank_statement",
    "quote",
    "credit_note",
    "delivery_note",
    "certificate",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

SEED = 42                 # one seed for sampling, splitting, training and few-shot folds
IMG_SIZE = 224            # deep-model input is IMG_SIZE x IMG_SIZE (grayscale replicated to 3 channels)
STORE_LONG_SIDE = 512     # stored pages: 8-bit grayscale PNG with this long side
PER_CLASS = 1200          # documents sampled per class from sinabis
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test, split by issuer
SPLITS = ("train", "val", "test")


def project_root() -> Path:
    """The project folder (two levels above this file: src/docclf/config.py)."""
    return Path(__file__).resolve().parents[2]


def is_smoke() -> bool:
    """True when the environment variable DOCCLF_SMOKE=1 asks for the tiny, CPU-only smoke run."""
    return os.environ.get("DOCCLF_SMOKE") == "1"


def artifacts_dir() -> Path:
    """Where every generated file goes: `artifacts/`, or `artifacts/smoke/` in smoke mode (created if missing)."""
    d = project_root() / "artifacts"
    if is_smoke():
        d = d / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cambodia_dir() -> Path:
    """The group's own Cambodian photo set: `data/cambodia/` (images/ + labels.csv).

    The environment variable DOCCLF_CAMBODIA_DIR points it at another folder (relative to the project root or
    absolute), e.g. `data/cambodia_unredacted` for a test run on photos that have not been redacted yet.
    """
    override = os.environ.get("DOCCLF_CAMBODIA_DIR")
    return project_root() / override if override else project_root() / "data" / "cambodia"
