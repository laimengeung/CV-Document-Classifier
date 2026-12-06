"""Metrics and prediction files.

Prediction files (parquet: path, label, pred, prob_<class> for the 8 classes) are the hand-off between
notebooks: every score, figure and the fusion step is recomputed from them, never from a live model.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import CLASSES

MERGED_NAME = "invoice+receipt"
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]


def _names(y: Sequence) -> np.ndarray:
    """Class indices or class names -> array of class names."""
    y = np.asarray(y)
    if y.dtype.kind in "iu":
        return np.array(CLASSES, dtype=object)[y]
    return y.astype(object)


def compute_metrics(y_true: Sequence, y_pred: Sequence, merge_invoice_receipt: bool = False) -> dict:
    """Accuracy, macro-F1, per-class F1 and the confusion matrix.

    - Macro-F1 and per-class F1 average only over classes present in `y_true`: on the small Cambodian set a
      missing class would otherwise add a meaningless F1 of 0.
    - `merge_invoice_receipt=True` maps receipt -> invoice in both truth and prediction (the two are often
      told apart only by paper size), and names the merged class "invoice+receipt".
    - The confusion matrix always spans all 8 classes (7 when merged), rows = true, columns = predicted.
    """
    t, p = _names(y_true), _names(y_pred)
    names = list(CLASSES)
    if merge_invoice_receipt:
        merge = np.vectorize(lambda c: MERGED_NAME if c in ("invoice", "receipt") else c, otypes=[object])
        t, p = merge(t), merge(p)
        names = [MERGED_NAME] + [c for c in CLASSES if c not in ("invoice", "receipt")]
    present = [c for c in names if c in set(t)]
    per_class = f1_score(t, p, labels=present, average=None, zero_division=0) if present else []
    return {
        "n": int(len(t)),
        "accuracy": float(accuracy_score(t, p)) if len(t) else float("nan"),
        "macro_f1": float(np.mean(per_class)) if present else float("nan"),
        "per_class_f1": {c: float(f) for c, f in zip(present, per_class)},
        "confusion": confusion_matrix(t, p, labels=names).tolist() if len(t) else [],
        "class_names": names,
    }


def save_predictions(paths: Sequence[str], labels: Sequence, probs: np.ndarray, out: Path) -> pd.DataFrame:
    """Write a prediction file: path, label (true class name), pred (argmax class name), prob_<class>."""
    probs = np.asarray(probs, dtype=np.float64)
    df = pd.DataFrame({"path": list(paths), "label": _names(labels).astype(str),
                       "pred": np.array(CLASSES)[probs.argmax(1)]})
    for j, col in enumerate(PROB_COLUMNS):
        df[col] = probs[:, j]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def probs_of(df: pd.DataFrame) -> np.ndarray:
    """The (N, 8) probability matrix of a prediction DataFrame, columns in CLASSES order."""
    return df[PROB_COLUMNS].to_numpy()


def _json_default(o):
    """Let json.dump handle numpy scalars and arrays."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def save_json(obj, path: Path) -> None:
    """Write `obj` as pretty-printed UTF-8 JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
