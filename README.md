# Business Document Classifier

AIN 320 Computer Vision, final project (AUPP, Fall 2026).

Given a photo or scan of a business document, the project predicts its type from its **visual layout**. It then
measures how well models trained on synthetic documents work on **real Cambodian documents** that the group
photographed and labeled.

**8 classes:** invoice · receipt · utility bill · bank statement · quote · credit note · delivery note ·
certificate

## What is in it

- **Data:** 9,600 pages (1,200 per class) rendered from the synthetic
  [sinabis-1m-synthetic-pdf](https://huggingface.co/datasets/sinabis-group/sinabis-1m-synthetic-pdf) dataset,
  split 70/15/15 so that no issuing company appears in two splits.
- **Five models compared:** an ORB bag-of-visual-words + SVM baseline, a small CNN trained from scratch,
  ResNet-50, EfficientNet-B0 and DiT (a document transformer).
- **Image techniques from the lectures:**
  - augmentation that simulates phone photos
  - a preprocessing chain for photos: filtering → Canny edges → dilation → page contour → homography warp →
    CLAHE → thresholding
- **Real-world test:** zero-shot and few-shot accuracy on the Cambodian photos.
- **Explainability:** Grad-CAM heat maps.
- **Last step:** an OCR text model (Tesseract) fused with the image model.
- **A Gradio demo.**

## Project layout

```
src/docclf/     the code (each module is documented at the top)
notebooks/      01-06: run these in order (00 was the initial dataset check)
tests/          small checks: issuer split, Cambodian labels and folds, robustness
data/cambodia/  the group's photos (images/), labels.csv, LABELING.md
artifacts/      everything the notebooks produce (models, predictions, figures)
app.py          the Gradio demo
docs/           design spec and implementation plan
```

## Running it on Google Colab

The project lives in Google Drive at `My Drive/document-classifier`. Open each notebook in Colab and choose
*Runtime → Run all*. The first cell mounts Drive and installs the requirements.

| # | Notebook | Runtime | Rough time |
|---|---|---|---|
| 01 | Build the dataset | CPU | 30–60 min |
| 02 | ORB baseline | CPU | 15–30 min |
| 03 | Train the deep models | **T4 GPU** | 1.5–2.5 h |
| 04 | Cambodian evaluation (needs `data/cambodia/labels.csv` + `images/`) | **T4 GPU** | 15–40 min |
| 05 | Figures and Grad-CAM | any | ~10 min |
| 06 | OCR text model and fusion | CPU | 30–60 min |

- **Run them in order.** Each notebook uses what the previous ones saved in `artifacts/`.
- **If Colab disconnects,** run the same notebook again. Finished steps are skipped, and training continues from
  its last epoch.
- **If labels change,** re-run 04 → 05 → 06. Notebook 04 notices that `labels.csv` changed and recomputes.
- **If the GPU runs out of memory** (most likely with DiT), set `BATCH_SIZE = 16` in notebook 03 and run it again.

### The demo

After notebook 03 (and optionally 06), run this in a Colab cell:

```
%cd /content/drive/MyDrive/document-classifier
!python app.py --share
```

It prints a public link. Upload a photo of a document to see the corrected page, the top-3 classes and the Grad-CAM
heat map. Once notebook 06 has run, it also shows the OCR text prediction and the fused prediction.

## Adding Cambodian photos

Read [data/cambodia/LABELING.md](data/cambodia/LABELING.md) first. In short:
- **Label by appearance**, not by the printed title.
- **Blur personal data** before adding a photo.
- **Use JPG, not HEIC.**
- **Save `labels.csv` as CSV UTF-8.**

`tools/redact.py` helps with this step. For each photo you draw black boxes over personal data. It saves a
redacted, upright, metadata-free copy into `data/cambodia/images/` and starts a draft `labels.csv`. Run
`python tools/redact.py --help` for the details.

## Running locally (quick check)

The local machine has no GPU, so locally the notebooks are only run in **smoke mode**: tiny data, 1 epoch, CPU.
Outputs go to `artifacts/smoke/`. From the project root:

```
pip install -r requirements.txt
python -m pytest
DOCCLF_SMOKE=1 python -m jupyter nbconvert --to notebook --execute --output-dir artifacts/smoke/executed notebooks/01_build_dataset.ipynb
```

Repeat the last command for notebooks 02 to 06, in order. Tesseract must be installed for notebook 06.

## Credits

- **Training data:** sinabis-1m-synthetic-pdf (CC BY 4.0).
- **Pretrained weights:** torchvision (ImageNet) and `microsoft/dit-base`.
- **Cambodian photos:** collected and labeled by the group.
