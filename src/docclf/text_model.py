"""Last project step: an OCR text classifier and its fusion with the image model.

The image models only see layout. The printed words ("TAX INVOICE", "RECEIPT", "Statement of account") carry
complementary evidence, so we
1. read the page with Tesseract OCR (English + Khmer),
2. classify the text with TF-IDF features (word 1-2-grams + character 3-5-grams) and logistic regression,
3. fuse: p = w * p_image + (1 - w) * p_text, with w tuned on the sinabis validation split.
Character n-grams make the text model robust to OCR spelling errors and work for Khmer, which has no spaces
between words.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import CLASS_TO_IDX, CLASSES


def ocr_image(img: Image.Image, lang: str = "eng+khm") -> str:
    """Tesseract OCR of a page (`--psm 3`: automatic page segmentation). Returns the recognised text."""
    import pytesseract   # imported here so the rest of the package works without Tesseract
    return pytesseract.image_to_string(img, lang=lang, config="--psm 3")


OCR_MAX_SIDE = 2400   # ~300 dpi for an A4 page: plenty for Tesseract, and fast enough on a CPU


def prepare_for_ocr(img: Image.Image, max_side: int = OCR_MAX_SIDE) -> Image.Image:
    """Shrink very large images (12 MP phone photos) so their long side is `max_side`; smaller ones are kept."""
    scale = max_side / max(img.size)
    if scale >= 1:
        return img
    return img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)


class TextClassifier:
    """TF-IDF (word 1-2-grams + char_wb 3-5-grams, sublinear tf) -> logistic regression."""

    def __init__(self, min_df: int = 2):
        self.min_df = min_df
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)),
                ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(max_iter=2000, C=4.0)),
        ])

    def fit(self, texts: Sequence[str], labels: Sequence[str],
            sample_weight: Sequence[float] | None = None) -> "TextClassifier":
        """Fit on non-blank texts only: a blank text (e.g. a scanned PDF without a text layer) says nothing about
        the class, and keeping it would teach the model that "no words" is evidence."""
        keep = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        X = [texts[i] for i in keep]
        y = [labels[i] for i in keep]
        params = {}
        if sample_weight is not None:
            params["clf__sample_weight"] = np.asarray(sample_weight, dtype=float)[keep]
        self.pipeline.fit(X, y, **params)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """(N, 8) probabilities, columns in CLASSES order (0 for classes not seen in fit)."""
        p = self.pipeline.predict_proba([t if isinstance(t, str) else "" for t in texts])
        out = np.zeros((len(p), len(CLASSES)))
        for j, c in enumerate(self.pipeline.classes_):
            out[:, CLASS_TO_IDX[c]] = p[:, j]
        return out

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "TextClassifier":
        return joblib.load(path)


def fuse(p_img: np.ndarray, p_txt: np.ndarray, w: float) -> np.ndarray:
    """Late fusion: a weighted average of the two models' class probabilities (w = image weight)."""
    return w * np.asarray(p_img) + (1 - w) * np.asarray(p_txt)


def tune_fusion_weight(p_img: np.ndarray, p_txt: np.ndarray, y_true: Sequence,
                       grid: Sequence[float] = np.linspace(0, 1, 11)) -> float:
    """The image weight w in `grid` that maximises macro-F1 of the fused prediction; ties go to the larger w
    (prefer the image model, which needs no OCR)."""
    y = np.array([CLASS_TO_IDX[v] if isinstance(v, str) else int(v) for v in y_true])
    best_w, best_f1 = None, -1.0
    for w in sorted(grid):                     # ascending, so ">=" keeps the larger w on ties
        f1 = f1_score(y, fuse(p_img, p_txt, w).argmax(1), average="macro")
        if f1 >= best_f1:
            best_w, best_f1 = float(w), f1
    return best_w

