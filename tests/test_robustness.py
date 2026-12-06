"""Regression checks from the final review: failure modes that only the real Colab run / real photos would hit.

- a photo where the page fills the frame must not be "corrected" to the item table inside it;
- a training checkpoint torn by a Colab disconnect must not make the run unresumable;
- a half-extracted dataset must not count as extracted;
- OCR input must be capped in size (12 MP phone photos).
"""
import zipfile

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

from docclf.data import ensure_local_dataset
from docclf.models import build_model
from docclf.preprocess import find_page_quad
from docclf.text_model import prepare_for_ocr
from docclf.train import TrainConfig, train_model


def _page_filling_frame() -> Image.Image:
    """Close-up photo: near-white paper everywhere, header text, a bordered item table, totals."""
    img = Image.new("L", (800, 1000), 245)
    d = ImageDraw.Draw(img)
    for y in range(60, 220, 30):                               # header / address lines
        d.rectangle([60, y, 60 + 300 + (y % 90), y + 12], fill=40)
    d.rectangle([80, 260, 720, 780], outline=20, width=6)      # the item table: ~42 % of the photo
    for y in range(300, 760, 40):
        d.line([(80, y), (720, y)], fill=60, width=2)
    d.rectangle([450, 820, 720, 850], fill=30)                 # totals
    return img


def test_page_filling_frame_is_not_cropped_to_table():
    assert find_page_quad(np.asarray(_page_filling_frame())) is None


def test_page_on_dark_desk_still_found():
    c = Image.new("L", (800, 600), 40)
    ImageDraw.Draw(c).polygon([(150, 80), (650, 120), (620, 560), (120, 520)], fill=255)
    assert find_page_quad(np.asarray(c)) is not None


def _toy_loader():
    x = torch.cat([-torch.ones(8, 3, 32, 32), torch.ones(8, 3, 32, 32)])
    y = torch.tensor([0] * 8 + [1] * 8)
    return DataLoader(TensorDataset(x, y), batch_size=8)


def test_torn_checkpoint_restarts_instead_of_crashing(tmp_path):
    dl = _toy_loader()
    train_model(build_model("simplecnn", num_classes=2), dl, dl, TrainConfig(epochs=1, amp=False), tmp_path, "cpu")
    last = tmp_path / "last.pt"
    last.write_bytes(last.read_bytes()[: last.stat().st_size // 2])      # a write cut off by a disconnect
    r = train_model(build_model("simplecnn", num_classes=2), dl, dl, TrainConfig(epochs=2, amp=False),
                    tmp_path, "cpu")
    assert len(r.history) == 2 and not list(tmp_path.glob("*.tmp"))


def test_half_extracted_dataset_is_extracted_again(tmp_path):
    zpath = tmp_path / "dataset.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("index.csv", "path,label\nimages/a.png,invoice\n")
        z.writestr("images/a.png", b"png")
    dest = tmp_path / "dataset"
    dest.mkdir()
    (dest / "index.csv").write_text("path,label\n")          # extraction interrupted after the first member
    ensure_local_dataset(zpath, dest)
    assert (dest / "images" / "a.png").exists()


def test_ocr_input_is_capped():
    assert max(prepare_for_ocr(Image.new("L", (4000, 3000)), max_side=2400).size) == 2400
    assert prepare_for_ocr(Image.new("L", (1000, 800)), max_side=2400).size == (1000, 800)
