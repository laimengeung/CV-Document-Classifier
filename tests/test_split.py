"""Check: the issuer split never puts one issuer in two splits, and keeps every class near 70/15/15.

A leak here would silently inflate every test score, so this is one of the project's three automated checks.
"""
import numpy as np
import pandas as pd

from docclf.build import issuer_group_split
from docclf.config import CLASSES


def _fixture() -> pd.DataFrame:
    """8 classes x 40 issuers x 5 docs; each doc's class (theme) is drawn at random."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(8 * 40):
        for d in range(5):
            rows.append({"file": f"doc_{i}_{d}.pdf", "issuer": f"iss_{i}", "label": rng.choice(CLASSES)})
    return pd.DataFrame(rows)


def test_no_issuer_leak_and_fractions():
    df = _fixture()
    out = issuer_group_split(df, seed=42)
    # one issuer, one split
    assert out.groupby("issuer")["split"].nunique().max() == 1
    # every class close to 70 % train, and present in val and test
    frac = out.groupby("label")["split"].value_counts(normalize=True)
    for c in CLASSES:
        assert abs(frac[c]["train"] - 0.70) < 0.10 and frac[c]["val"] > 0 and frac[c]["test"] > 0
