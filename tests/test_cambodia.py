"""Checks for the Cambodian label file and the few-shot folds.

These guard the two silent failure modes of the real-data evaluation:
- a labels.csv saved from Excel / Google Sheets (BOM, Khmer text, "Utility Bill ", "Yes") parsing wrongly;
- a photo source (shop, company) appearing in both train and test of a fold, which would inflate few-shot scores.
"""
import csv as csvmod
from pathlib import Path

import pytest
from PIL import Image

from docclf.cambodia import LABEL_COLUMNS, load_labels, make_folds, make_source_folds


def _rows() -> list[dict]:
    """The fixture label table (see the plan, Task 4)."""
    rows = []

    def add(label, n, sources, subtype="", ambiguous_idx=()):
        for i in range(n):
            rows.append({"filename": f"{label}_{i:02d}.jpg", "label": label, "subtype": subtype,
                         "source": sources[i % len(sources)], "printed_title": label,
                         "ambiguous": "yes" if i in ambiguous_idx else "no", "notes": ""})

    add("utility_bill", 10, ["EDC"], subtype="electricity")
    add("invoice", 14, ["shop_a", "shop_b", "shop_c", "shop_d", "shop_e"], ambiguous_idx=(3,))
    add("quote", 3, ["co_a", "co_b"])
    add("receipt", 10, ["cafe_a", "cafe_b", "cafe_c"])
    add("bank_statement", 10, ["aba", "acleda", "wing", "canadia"])
    add("credit_note", 10, ["co_c", "co_d", "co_e"])
    add("delivery_note", 10, ["co_f", "co_g", "co_h", "co_i"])
    add("certificate", 10, ["mof", "moc", "uni"])
    rows.append({"filename": "menu_00.jpg", "label": "other", "subtype": "", "source": "restaurant",
                 "printed_title": "menu", "ambiguous": "", "notes": ""})
    # Row 0 as a person would type it in Excel/Sheets: capitals, trailing space, "Yes", Khmer notes.
    rows[0].update(label="Utility Bill ", subtype="Electricity", ambiguous="Yes", notes="វិក្កយបត្រ")
    return rows


def _write(folder: Path, rows: list[dict], skip_images: set[str] = frozenset()) -> tuple[Path, Path]:
    imgs = folder / "images"
    imgs.mkdir()
    for r in rows:
        if r["filename"] not in skip_images:
            Image.new("RGB", (40, 60), "white").save(imgs / r["filename"])
    csv_path = folder / "labels.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:   # utf-8-sig = with BOM, like Excel
        w = csvmod.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return csv_path, imgs


@pytest.fixture
def fixture(tmp_path):
    return _write(tmp_path, _rows())


@pytest.fixture
def fixture_missing(tmp_path):
    rows = _rows()
    rows.append({**rows[5], "filename": "missing_photo.jpg"})
    return _write(tmp_path, rows, skip_images={"missing_photo.jpg"})


def test_labels_parse_excel_style(fixture):
    csv, imgs = fixture
    df = load_labels(csv, imgs)
    assert df.loc[0, "label"] == "utility_bill" and bool(df.loc[0, "ambiguous"]) is True
    assert df.loc[0, "subtype"] == "electricity" and df.loc[0, "notes"] == "វិក្កយបត្រ"


def test_missing_image_named(fixture_missing):
    csv, imgs = fixture_missing
    with pytest.raises(ValueError, match="missing_photo.jpg"):
        load_labels(csv, imgs)


def test_folds(fixture):
    csv, imgs = fixture
    df = load_labels(csv, imgs)
    plan = make_folds(df)
    assert plan.same_template == {"utility_bill"} and plan.test_only_classes == {"quote"}
    for f in plan.folds:
        tr, te = df.iloc[f.train], df.iloc[f.test]
        assert not tr.ambiguous.any() and tr.label.isin(["quote", "other"]).sum() == 0
        assert tr.groupby("label").size().max() <= 8
        for c in set(tr.label) - plan.same_template:
            assert not set(tr[tr.label == c].source) & set(te[te.label == c].source)


def test_source_folds_test_every_photo_once(fixture):
    csv, imgs = fixture
    df = load_labels(csv, imgs)
    plan = make_source_folds(df)
    tested = [p for f in plan.folds for p in f.test]
    in_scope = [i for i in range(len(df)) if df.iloc[i].in_scope]
    assert sorted(tested) == sorted(in_scope)            # each in-scope photo exactly once; `other` never
    assert plan.same_template == {"utility_bill"} and plan.test_only_classes == {"quote"}


def test_source_folds_no_leak_and_use_all_training_photos(fixture):
    csv, imgs = fixture
    df = load_labels(csv, imgs)
    plan = make_source_folds(df)
    for f in plan.folds:
        assert not set(f.train) & set(f.test)
        tr, te = df.iloc[f.train], df.iloc[f.test]
        assert not tr.ambiguous.any() and not tr.label.isin(["quote", "other"]).any()
        for c in set(df.label) - {"quote", "other"}:
            expected = {i for i in range(len(df)) if df.iloc[i].label == c and not df.iloc[i].ambiguous
                        and i not in f.test}
            assert {i for i in f.train if df.iloc[i].label == c} == expected
            if c not in plan.same_template:
                assert not set(tr[tr.label == c].source) & set(te[te.label == c].source)


# --- regression checks from the final review -------------------------------------------------------------------
import pandas as pd

from docclf.cambodia import labels_fingerprint, photo_metrics, title_class


def test_metrics_use_current_labels_not_cached_ones(fixture):
    """A label corrected after predictions were cached must be scored with its new value."""
    csv, imgs = fixture
    df = load_labels(csv, imgs)
    stale = pd.DataFrame({"path": df["filename"], "label": "receipt", "pred": df["label"]})
    assert photo_metrics(stale, df)["strict_accuracy"] == 1.0


def test_fingerprint_changes_with_labels(fixture):
    csv, imgs = fixture
    df = load_labels(csv, imgs)
    edited = df.copy()
    edited.loc[1, "label"] = "receipt"
    assert labels_fingerprint(df) == labels_fingerprint(load_labels(csv, imgs))
    assert labels_fingerprint(df) != labels_fingerprint(edited)


def test_heic_rejected_with_clear_message(tmp_path):
    rows = _rows()
    rows.append({**rows[5], "filename": "IMG_0001.HEIC"})
    csv, imgs = _write(tmp_path, rows, skip_images={"IMG_0001.HEIC"})
    (imgs / "IMG_0001.HEIC").write_bytes(b"fake-heic-bytes")   # PIL cannot write HEIC: fake bytes
    with pytest.raises(ValueError, match="IMG_0001.HEIC.*JPG"):
        load_labels(csv, imgs)


def test_excel_empty_rows_ignored(fixture):
    csv, imgs = fixture
    with open(csv, "a", encoding="utf-8") as f:
        f.write(",,,,,,\n,,,,,,\n")
    assert len(load_labels(csv, imgs)) == len(_rows())


def test_non_utf8_csv_gets_clear_message(tmp_path):
    csv, imgs = _write(tmp_path, _rows()[:3])
    text = csv.read_text(encoding="utf-8-sig").replace("វិក្កយបត្រ", "")
    csv.write_bytes(text.replace("EDC", "ÉDC").encode("cp1252"))    # Excel "CSV (Comma delimited)" on Windows
    with pytest.raises(ValueError, match="UTF-8"):
        load_labels(csv, imgs)


def test_title_class_maps_free_text_titles():
    assert title_class("tax_invoice") == "invoice"
    assert title_class("official_receipt") == "receipt"
    assert title_class("វិក្កយបត្រ") == "invoice"
    assert title_class("statement_of_account") == "bank_statement"
    assert title_class("invoice_/_receipt") == "both"
    assert title_class("menu") is None
