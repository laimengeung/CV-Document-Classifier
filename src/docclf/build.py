"""Build the 8-class training set from the sinabis-1m-synthetic-pdf dataset.

Steps (driven by notebook 01):
1. `load_metadata`      read the metadata parquet shards and keep our 8 classes
2. `sample_per_class`   sample N documents per class among the PDFs actually present in the downloaded zip
3. `issuer_group_split` split 70/15/15 so that no issuing company appears in two splits (no leakage)
4. `build_dataset`      render page 1 of every PDF to a 512-px grayscale PNG and write index.csv + texts.parquet
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf  # PyMuPDF: renders PDF pages to pixels
from PIL import Image

from .config import CLASSES, SEED, SPLIT_RATIOS, SPLITS, STORE_LONG_SIDE

# Metadata columns we need. `issuer_id` is the stable company key; `issuer` is only its display name.
_META_COLUMNS = ["file", "theme", "issuer_id", "issuer", "scanned", "lang", "text"]


def load_metadata(parquet_paths: list[Path], classes: list[str] = CLASSES) -> pd.DataFrame:
    """Read sinabis metadata shards and keep only rows of the requested classes.

    Returns columns `file, theme, issuer, issuer_name, scanned, lang, text, label`, where
    - `issuer` is the unique company id (used for the leakage-free split),
    - `issuer_name` is the human-readable company name,
    - `label` equals `theme` (the document type).
    """
    frames = []
    for p in parquet_paths:
        # Filter while reading so the 11 other classes never reach memory.
        df = pd.read_parquet(p, columns=_META_COLUMNS, filters=[("theme", "in", list(classes))])
        frames.append(df)
    meta = pd.concat(frames, ignore_index=True)
    meta = meta.rename(columns={"issuer": "issuer_name", "issuer_id": "issuer"})
    meta["text"] = meta["text"].fillna("")
    meta["label"] = meta["theme"]
    return meta[["file", "theme", "issuer", "issuer_name", "scanned", "lang", "text", "label"]]


def sample_per_class(meta: pd.DataFrame, zip_names: set[str], per_class: int, seed: int) -> pd.DataFrame:
    """Randomly sample up to `per_class` documents of each class, among files present in the zip.

    Sampling is uniform within a class, so the dataset's natural mix of scanned/clean pages and of languages
    is preserved.
    """
    available = meta[meta["file"].isin(zip_names)]
    parts = []
    for label, group in available.groupby("label", sort=True):
        n = min(per_class, len(group))
        if n < per_class:
            print(f"warning: class {label!r} has only {n} documents in the zip (wanted {per_class})")
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def issuer_group_split(df: pd.DataFrame, ratios: tuple[float, float, float] = SPLIT_RATIOS,
                       seed: int = SEED) -> pd.DataFrame:
    """Assign each issuer, with all its documents, to one split, keeping every class near `ratios`.

    Greedy algorithm: issuers are visited from largest to smallest (ties broken by a seeded shuffle). Each one
    goes to the split whose per-class quotas it fills best, i.e. the split maximising
        sum over its classes c of  n_c * (target[c][s] - count[c][s]) / target[c][s]
    where n_c is the issuer's number of documents of class c. Large issuers are placed first, while every
    split still has room; small ones then fine-tune the fractions.

    Returns a copy of `df` with a new `split` column in {"train", "val", "test"}.
    """
    out = df.copy()
    labels = sorted(out["label"].unique())
    li = {c: i for i, c in enumerate(labels)}

    # target[c, s] = how many documents of class c split s should get; count[c, s] = how many it has so far
    class_totals = out["label"].value_counts()
    target = np.array([[r * class_totals[c] for r in ratios] for c in labels], dtype=float)
    count = np.zeros_like(target)

    # Per-issuer class counts, as a (n_issuers, n_classes) matrix.
    per_issuer = out.groupby(["issuer", "label"]).size().unstack(fill_value=0).reindex(columns=labels,
                                                                                       fill_value=0)

    # Order: seeded shuffle first, then a *stable* sort by size, so ties keep the shuffled order.
    rng = np.random.default_rng(seed)
    issuers = per_issuer.index.to_numpy()
    issuers = issuers[rng.permutation(len(issuers))]
    sizes = per_issuer.loc[issuers].sum(axis=1).to_numpy()
    issuers = issuers[np.argsort(-sizes, kind="stable")]

    assignment = {}
    for issuer in issuers:
        n_c = per_issuer.loc[issuer].to_numpy(dtype=float)          # this issuer's docs per class
        # Remaining relative room of each split, weighted by how many docs of each class the issuer brings.
        room = (target - count) / np.maximum(target, 1e-9)
        score = (n_c[:, None] * room).sum(axis=0)
        s = int(np.argmax(score))
        assignment[issuer] = SPLITS[s]
        count[:, s] += n_c

    out["split"] = out["issuer"].map(assignment)
    return out


def render_first_page(pdf_bytes: bytes, long_side: int = STORE_LONG_SIDE) -> Image.Image:
    """Render page 1 of a PDF to an 8-bit grayscale PIL image whose long side is `long_side` pixels.

    The page is rendered at twice the target size and then downscaled with a Lanczos filter, which keeps thin
    table lines and small text cleaner than rendering directly at low resolution.
    """
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[0]
        zoom = 2.0 * long_side / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    scale = long_side / max(img.size)
    new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(new_size, Image.LANCZOS)


def build_dataset(zf: zipfile.ZipFile, sampled: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Render every sampled PDF and write the dataset folder.

    Layout of `out_dir`:
        images/<split>/<label>/<stem>.png   page 1, grayscale, long side 512
        index.csv                           path, label, split, issuer, scanned, lang  (path relative, '/')
        texts.parquet                       path, text   (embedded PDF text, for the OCR step)

    PNGs that already exist are kept (so an interrupted build resumes). PDFs that fail to render are skipped
    and counted. Returns the index as a DataFrame.
    """
    out_dir = Path(out_dir)
    rows, texts, failed = [], [], 0
    for i, r in enumerate(sampled.itertuples(index=False), start=1):
        rel = f"images/{r.split}/{r.label}/{Path(r.file).stem}.png"
        dst = out_dir / rel
        if not dst.exists():
            try:
                img = render_first_page(zf.read(r.file))
            except Exception as e:  # a corrupt or unreadable PDF must not stop a 10k-document build
                failed += 1
                print(f"skip {r.file}: {type(e).__name__}: {e}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, format="PNG")
        rows.append({"path": rel, "label": r.label, "split": r.split, "issuer": r.issuer,
                     "scanned": bool(r.scanned), "lang": r.lang})
        texts.append({"path": rel, "text": r.text})
        if i % 500 == 0:
            print(f"  rendered {i}/{len(sampled)}")

    print(f"build_dataset: {len(rows)} pages written, {failed} PDFs failed to render")
    index = pd.DataFrame(rows)
    index.to_csv(out_dir / "index.csv", index=False)
    pd.DataFrame(texts).to_parquet(out_dir / "texts.parquet", index=False)
    return index

