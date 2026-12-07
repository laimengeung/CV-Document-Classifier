"""Checks for the OCR text model: no personal numbers in its vocabulary, and no test-fold peeking in fusion.

- The demo text model is trained on unredacted OCR; digits (phone, account, ID numbers) must never become features.
- The fusion weight used to score fold k must be tuned on the other folds only.
"""
import numpy as np

from docclf.config import CLASS_TO_IDX, CLASSES
from docclf.text_model import TextClassifier, loo_fusion_weights


def test_text_model_vocabulary_has_no_digits():
    tm = TextClassifier(min_df=1).fit(["invoice 0123456", "receipt ៩៩៩ cash"], ["invoice", "receipt"])
    for _, vec in tm.pipeline.named_steps["features"].transformer_list:
        assert not any(ch.isdigit() for term in vec.vocabulary_ for ch in term)


def test_loo_fusion_weight_ignores_its_own_fold():
    y = ["invoice", "receipt"] * 6
    good = np.eye(len(CLASSES))[[CLASS_TO_IDX[c] for c in y]]
    bad = np.roll(good, 1, axis=1)
    folds = [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
    w = loo_fusion_weights(good, bad, y, folds)              # image right, text wrong everywhere
    assert set(w) == {0, 1, 2} and all(v == 1.0 for v in w.values())
    txt = bad.copy()
    txt[[0, 1, 6, 7]] = good[[0, 1, 6, 7]]                   # change only fold 0's text
    assert loo_fusion_weights(good, txt, y, folds)[0] == w[0]
