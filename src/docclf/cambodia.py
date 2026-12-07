"""The group's Cambodian photo set: label-file parsing and leakage-free few-shot folds.

labels.csv is filled by hand, usually in Excel or Google Sheets, so `load_labels` is forgiving about formatting
(byte-order mark, capitals, stray spaces, "Yes"/"No") but strict about content: any bad value, missing photo or
duplicate row raises a ValueError that names the offending rows or files.

`make_folds` builds a 5-fold few-shot protocol grouped by `source` (the shop/company/institution a document
comes from): a source is never in both train and test of the same fold, so few-shot scores measure transfer
to new issuers rather than memorised templates.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, SEED

LABEL_COLUMNS = ["filename", "label", "subtype", "source", "printed_title", "ambiguous", "notes"]
SUBTYPES = {"electricity", "water", ""}
# Formats PIL can open out of the box. iPhone HEIC photos are NOT among them: they must be exported as JPG.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Keywords that map a free-text printed title to the class it names (English and Khmer), for the
# "form vs title" analysis. Matched as substrings of the canonical title (lower-case, spaces -> "_").
TITLE_KEYWORDS = {
    "invoice": ["invoice", "វិក្កយបត្រ"],
    "receipt": ["receipt", "បង្កាន់ដៃ"],
    "utility_bill": ["utility", "electricity", "water_bill", "edc"],
    "bank_statement": ["statement", "របាយការណ៍គណនី"],
    "quote": ["quotation", "quote", "សម្រង់តម្លៃ"],
    "credit_note": ["credit_note", "credit_memo", "ប័ណ្ណឥណទាន", "ឥណទាន"],
    "delivery_note": ["delivery", "ប័ណ្ណប្រគល់ទំនិញ", "ប័ណ្ណដឹកជញ្ជូន"],
    "certificate": ["certificate", "វិញ្ញាបនបត្រ"],
}

_TRUE = {"yes", "y", "true", "1"}
_FALSE = {"no", "n", "false", "0", ""}


def _canon(s: pd.Series) -> pd.Series:
    """Canonical form of a categorical cell: trimmed, lower-case, inner spaces -> one underscore."""
    return s.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)


def _row_ref(idx) -> str:
    """CSV line number of a DataFrame row (line 1 is the header)."""
    return f"line {idx + 2}"


def load_labels(csv_path: Path, images_dir: Path) -> pd.DataFrame:
    """Read and validate `labels.csv`.

    Returns one row per photo with canonical values, a boolean `ambiguous`, and `in_scope` (label != "other").
    `df.attrs["unlabeled_images"]` lists photos in `images_dir` that have no row.
    `df.attrs["unsupported_images"]` lists files in `images_dir` in a format we cannot read (e.g. HEIC).
    Raises ValueError (listing every problem found) on: a file that is not UTF-8, a missing column, an unknown
    label/subtype/ambiguous value, an empty source, a duplicate filename, an unsupported image format, or a row
    whose photo does not exist. Completely empty rows (left behind by spreadsheet editors) are ignored.
    """
    # utf-8-sig strips the byte-order mark Excel writes; dtype=str keeps "1"/"0" and Khmer text untouched.
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except UnicodeDecodeError as e:
        raise ValueError(f"{csv_path} is not UTF-8 text ({e.reason} at byte {e.start}). In Excel use "
                         f"'Save As -> CSV UTF-8 (Comma delimited)'; in Google Sheets 'Download -> CSV'.") from e
    df.columns = [c.strip().lower() for c in df.columns]
    missing_cols = [c for c in LABEL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{csv_path}: missing column(s) {missing_cols}; expected {LABEL_COLUMNS}")
    df = df[LABEL_COLUMNS].copy()
    df = df[df.apply(lambda r: any(v.strip() for v in r), axis=1)].reset_index(drop=True)   # drop ",,,,,," rows

    df["filename"] = df["filename"].str.strip()
    for col in ("label", "subtype", "printed_title"):
        df[col] = _canon(df[col])
    df["source"] = df["source"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    df["notes"] = df["notes"].str.strip()

    errors: list[str] = []

    # ambiguous: yes/no/true/false/1/0/empty -> bool
    amb = df["ambiguous"].str.strip().str.lower()
    bad = ~amb.isin(_TRUE | _FALSE)
    errors += [f"{_row_ref(i)} ({df.at[i, 'filename']}): ambiguous={df.at[i, 'ambiguous']!r} is not yes/no"
               for i in df.index[bad]]
    df["ambiguous"] = amb.isin(_TRUE).astype(bool)

    allowed = set(CLASSES) | {"other"}
    for i in df.index[~df["label"].isin(allowed)]:
        errors.append(f"{_row_ref(i)} ({df.at[i, 'filename']}): label={df.at[i, 'label']!r} not in "
                      f"{sorted(allowed)}")
    for i in df.index[~df["subtype"].isin(SUBTYPES)]:
        errors.append(f"{_row_ref(i)} ({df.at[i, 'filename']}): subtype={df.at[i, 'subtype']!r} must be "
                      f"electricity, water or empty")
    for i in df.index[(df["subtype"] != "") & (df["label"] != "utility_bill")]:
        errors.append(f"{_row_ref(i)} ({df.at[i, 'filename']}): subtype is only for utility_bill rows")

    df["in_scope"] = df["label"] != "other"
    for i in df.index[df["in_scope"] & (df["source"] == "")]:
        errors.append(f"{_row_ref(i)} ({df.at[i, 'filename']}): source is empty (needed for the folds)")

    for i in df.index[df["filename"] == ""]:
        errors.append(f"{_row_ref(i)}: filename is empty")
    dup = df["filename"].duplicated(keep=False) & (df["filename"] != "")
    for name in sorted(df.loc[dup, "filename"].unique()):
        lines = ", ".join(_row_ref(i) for i in df.index[df["filename"] == name])
        errors.append(f"duplicate filename {name} ({lines})")

    # Labels and files must agree: every row needs its photo; photos without a row are reported, not fatal.
    images_dir = Path(images_dir)
    files = [p for p in images_dir.iterdir() if p.is_file()] if images_dir.is_dir() else []
    on_disk = {p.name for p in files if p.suffix.lower() in IMAGE_EXTENSIONS}
    unsupported = {p.name for p in files
                   if p.suffix.lower() not in IMAGE_EXTENSIONS and p.name.lower() != "desktop.ini"
                   and not p.name.startswith(".")}
    named = df["filename"] != ""
    bad_format = named & ~df["filename"].str.lower().str.endswith(tuple(IMAGE_EXTENSIONS))
    for i in df.index[bad_format]:
        errors.append(f"{_row_ref(i)}: {df.at[i, 'filename']} is not a supported image format; export it as JPG "
                      f"(iPhone: Settings -> Camera -> Formats -> Most Compatible)")
    for i in df.index[named & ~bad_format & ~df["filename"].isin(on_disk)]:
        errors.append(f"{_row_ref(i)}: image {df.at[i, 'filename']} not found in {images_dir}")

    if errors:
        raise ValueError(f"{csv_path}: {len(errors)} problem(s):\n  " + "\n  ".join(errors))

    df.attrs["unlabeled_images"] = sorted(on_disk - set(df["filename"]))
    df.attrs["unsupported_images"] = sorted(unsupported)
    return df


def labels_fingerprint(labels: pd.DataFrame) -> str:
    """A short hash of everything in the label table that predictions and folds depend on.

    Notebook 04 stores it next to its cached predictions; if labels.csv changes (labels corrected, photos added
    or removed), the fingerprint changes and the stale caches are discarded instead of being silently reused.
    """
    import hashlib

    cols = ["filename", "label", "subtype", "source", "ambiguous"]
    table = labels[cols].sort_values("filename").to_csv(index=False)
    return hashlib.sha256(table.encode("utf-8")).hexdigest()[:16]


def title_class(title: str) -> str | None:
    """The class a printed title names, by keyword: "tax_invoice" -> "invoice", "វិក្កយបត្រ" -> "invoice".

    Returns "both" if the title names more than one class (e.g. "invoice_/_receipt") or is "both", and None if it
    names none (e.g. "menu", "none", empty).
    """
    t = (title or "").strip().lower()
    if t == "both":
        return "both"
    hits = {c for c, words in TITLE_KEYWORDS.items() if any(w in t for w in words)}
    if len(hits) > 1:
        return "both"
    return hits.pop() if hits else None


def photo_metrics(preds: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """All Cambodian metrics for one prediction table (columns path, pred; path = photo filename).

    The true label is always taken from `labels` (the current labels.csv), never from a `label` column cached in
    `preds`, so a label corrected after predictions were saved is scored correctly. Out-of-scope photos are
    dropped. Returns n, strict accuracy and macro-F1 (over classes present), invoice+receipt merged accuracy,
    accuracy excluding ambiguous photos, and utility-bill accuracy per subtype (NaN where a group is empty).
    """
    from .evaluate import compute_metrics   # local import: evaluate is not needed for label parsing

    p = preds.drop(columns=["label"], errors="ignore").merge(
        labels[["filename", "label", "subtype", "ambiguous", "in_scope"]], left_on="path", right_on="filename")
    p = p[p["in_scope"]]
    strict = compute_metrics(p["label"], p["pred"])
    clear = p[~p["ambiguous"]]
    row = {"n": strict["n"], "strict_accuracy": strict["accuracy"], "strict_macro_f1": strict["macro_f1"],
           "merged_accuracy": compute_metrics(p["label"], p["pred"], merge_invoice_receipt=True)["accuracy"],
           "accuracy_excl_ambiguous": float((clear["label"] == clear["pred"]).mean()) if len(clear) else np.nan}
    for s in ("electricity", "water"):
        u = p[(p["label"] == "utility_bill") & (p["subtype"] == s)]
        row[f"utility_{s}_accuracy"] = float((u["pred"] == "utility_bill").mean()) if len(u) else np.nan
    return row


@dataclass
class Fold:
    """Row positions (into the labels DataFrame) used for fine-tuning and for testing in one fold."""
    train: list[int] = field(default_factory=list)
    test: list[int] = field(default_factory=list)


@dataclass
class FoldPlan:
    folds: list[Fold]
    same_template: set[str]       # classes whose photos all come from one source (e.g. EDC bills)
    test_only_classes: set[str]   # classes too small to fine-tune on (< min_class_size photos)


def _assign_sources(photos_by_source: dict[str, list[int]], n_folds: int, rng: random.Random) -> dict[str, int]:
    """Whole sources to folds: largest source first, each to the fold holding the fewest photos so far
    (seeded random choice among ties). Returns source -> fold."""
    sources = list(photos_by_source)
    rng.shuffle(sources)                                           # seeded tie-break ...
    sources.sort(key=lambda s: -len(photos_by_source[s]))         # ... kept by the stable sort
    load = [0] * n_folds
    fold_of_source: dict[str, int] = {}
    for s in sources:
        least = min(load)
        k = rng.choice([i for i in range(n_folds) if load[i] == least])
        fold_of_source[s] = k
        load[k] += len(photos_by_source[s])
    return fold_of_source


def make_folds(df: pd.DataFrame, n_folds: int = 5, pool_per_class: int = 10, max_train_per_class: int = 8,
               min_class_size: int = 5, seed: int = SEED) -> FoldPlan:
    """Build the few-shot folds, class by class (row positions refer to `df`'s order).

    For each in-scope class:
    - fewer than `min_class_size` photos: test-only, every photo in every fold's test set;
    - otherwise a *pool* of up to `pool_per_class` non-ambiguous photos is drawn round-robin across sources,
      and the pool is split over the folds:
        * >= 2 sources: whole sources go to folds (largest first, each to the fold with the fewest pool photos
          of the class), so a source is never in both train and test of a fold;
        * 1 source ("same-template", e.g. all EDC bills): photos are dealt round-robin; reported separately;
    - fold k tests on its own pool photos and fine-tunes on a sample of <= `max_train_per_class` pool photos of
      the other folds;
    - photos outside the pool ("extras": overflow and ambiguous photos) are never used for training; they are
      tested in the fold that holds their source out, or in every fold if their source never trains.
    """
    rng = random.Random(seed)
    folds = [Fold() for _ in range(n_folds)]
    test_sets = [set() for _ in range(n_folds)]
    same_template: set[str] = set()
    test_only: set[str] = set()

    pos = pd.Series(range(len(df)), index=df.index)     # label index -> row position
    for c in CLASSES:
        rows_c = df[(df["label"] == c) & df["in_scope"]]
        if rows_c.empty:
            continue
        all_pos = [int(pos[i]) for i in rows_c.index]
        if len(rows_c) < min_class_size:
            test_only.add(c)
            for t in test_sets:
                t.update(all_pos)
            continue

        # --- pool: round-robin across sources (sources and their photos in seeded random order)
        eligible = rows_c[~rows_c["ambiguous"]]
        by_source = {s: [int(pos[i]) for i in g.index] for s, g in eligible.groupby("source", sort=True)}
        for lst in by_source.values():
            rng.shuffle(lst)
        order = sorted(by_source)
        rng.shuffle(order)
        pool_by_source: dict[str, list[int]] = {s: [] for s in order}
        queues = {s: list(by_source[s]) for s in order}
        n_pool = 0
        while n_pool < pool_per_class and any(queues.values()):
            for s in order:
                if queues[s] and n_pool < pool_per_class:
                    pool_by_source[s].append(queues[s].pop(0))
                    n_pool += 1
        pool_by_source = {s: p for s, p in pool_by_source.items() if p}
        pool = {p for lst in pool_by_source.values() for p in lst}

        # --- assign pool photos to folds
        fold_of: dict[int, int] = {}          # row position -> fold
        fold_of_source: dict[str, int] = {}
        if len(pool_by_source) >= 2:
            fold_of_source = _assign_sources(pool_by_source, n_folds, rng)
            for s, k in fold_of_source.items():
                for p in pool_by_source[s]:
                    fold_of[p] = k
        else:
            same_template.add(c)
            dealt = sorted(pool)
            rng.shuffle(dealt)
            for j, p in enumerate(dealt):
                fold_of[p] = j % n_folds

        for k in range(n_folds):
            test_sets[k].update(p for p in pool if fold_of[p] == k)
            others = sorted(p for p in pool if fold_of[p] != k)
            folds[k].train.extend(rng.sample(others, min(max_train_per_class, len(others))))

        # --- extras: test-only, in the fold that holds their source out (or every fold)
        for i in rows_c.index:
            p = int(pos[i])
            if p in pool:
                continue
            src = rows_c.at[i, "source"]
            if c not in same_template and src in fold_of_source:
                test_sets[fold_of_source[src]].add(p)
            else:
                for t in test_sets:
                    t.add(p)

    for f, t in zip(folds, test_sets):
        f.train.sort()
        f.test = sorted(t)
    return FoldPlan(folds=folds, same_template=same_template, test_only_classes=test_only)



def make_source_folds(df: pd.DataFrame, n_folds: int = 5, min_class_size: int = 5, seed: int = SEED) -> FoldPlan:
    """Source-grouped folds that use every photo: each in-scope photo is tested in exactly one fold.

    Unlike `make_folds` (a 10-photo pool per class, <= 8 training photos), this fine-tunes on everything it may:
    - a class with >= `min_class_size` photos and >= 2 sources: whole sources go to folds (`_assign_sources`);
      fold k tests every photo of its sources (ambiguous ones included) and trains on every *non-ambiguous*
      photo of the class from the other folds' sources, so no source is in both train and test of a fold;
    - a class with one source ("same-template"): its photos are dealt round-robin to folds, reported separately;
    - a class with < `min_class_size` photos ("test-only"): its photos are dealt round-robin, never trained on;
    - `other` (out of scope): in no train or test set.
    Row positions refer to `df`'s order.
    """
    rng = random.Random(seed)
    test_sets: list[set[int]] = [set() for _ in range(n_folds)]
    class_rows: dict[str, list[int]] = {}
    same_template: set[str] = set()
    test_only: set[str] = set()

    pos = pd.Series(range(len(df)), index=df.index)     # label index -> row position
    for c in CLASSES:
        rows_c = df[(df["label"] == c) & df["in_scope"]]
        if rows_c.empty:
            continue
        all_pos = [int(pos[i]) for i in rows_c.index]
        class_rows[c] = all_pos
        by_source = {s: [int(pos[i]) for i in g.index] for s, g in rows_c.groupby("source", sort=True)}
        if len(rows_c) < min_class_size or len(by_source) < 2:
            (test_only if len(rows_c) < min_class_size else same_template).add(c)
            dealt = sorted(all_pos)
            rng.shuffle(dealt)
            for j, p in enumerate(dealt):
                test_sets[j % n_folds].add(p)
        else:
            for s, k in _assign_sources(by_source, n_folds, rng).items():
                test_sets[k].update(by_source[s])

    ambiguous = {int(pos[i]) for i in df.index[df["ambiguous"]]}
    folds = []
    for t in test_sets:
        train = [p for c, ps in class_rows.items() if c not in test_only
                 for p in ps if p not in t and p not in ambiguous]
        folds.append(Fold(train=sorted(train), test=sorted(t)))
    return FoldPlan(folds=folds, same_template=same_template, test_only_classes=test_only)
