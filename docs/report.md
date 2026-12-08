# From Synthetic Pages to Cambodian Paper: Classifying Business Documents by Layout, Text and Both

**[Author names]**
AIN 320 Computer Vision · American University of Phnom Penh · Fall 2026 final project

---

## Abstract

We classify photos and scans of business documents into eight types: invoice, receipt, utility bill, bank
statement, quote, credit note, delivery note and certificate. The training data is 9,600 pages rendered from the
synthetic *sinabis-1m-synthetic-pdf* dataset. The pages are split so that no issuing company appears in two splits.

We compare five image classifiers:
- a classical ORB bag-of-visual-words + SVM baseline;
- a small CNN trained from scratch;
- ResNet-50;
- EfficientNet-B0;
- the Document Image Transformer (DiT).

On the synthetic test split the pretrained models are nearly perfect: ResNet-50 reaches 98.8 % accuracy and 0.988
macro-F1, against 77.7 % for ORB.

We then test on **258 Cambodian documents that the group photographed and labeled**, and these results are far
lower. The best model reaches only 36.4 % strict accuracy (macro-F1 0.220) before adaptation. It labels most
documents "receipt", because Cambodian invoice pads look like receipts.

Two findings stand out:
- **Simulating phone photos during training matters more than any preprocessing.** It triples real-world accuracy
  (12.4 % → 36.4 %) while leaving the synthetic score unchanged.
- **Fine-tuning has to be done properly.** A first attempt made about 15 weight updates and did not help. A second
  recipe uses class-balanced sampling, mixes in synthetic pages and makes 400 updates. With it, ResNet-50 reaches
  **91.5 % strict accuracy** (macro-F1 0.578) and DiT 88.8 % (0.563). We measure this with 5-fold
  cross-validation in which a shop's photos never appear in both training and test.

An OCR text model (Tesseract `eng+khm`, TF-IDF + logistic regression) reaches 88.0 % accuracy and the best
macro-F1 (0.671). Fusing image and text gives the most balanced result (DiT + text: 89.5 % accuracy, macro-F1
0.670).

The two kinds of model fail in opposite places. OCR reads what a document *calls itself*, and in Cambodia that
often disagrees with what it *is*. In 43 of 258 photos the printed title names another class, for example
receipts titled "Tax Invoice" and electricity bills titled វិក្កយបត្រ ("invoice"). The image model follows the
layout and gets these right. We release a Gradio demo that lets the user switch between ResNet-50 (with Grad-CAM)
and DiT, and that shows the text and fused predictions.

---

## 1. Introduction

Small businesses in Cambodia still run on paper: invoice books, thermal receipts, EDC electricity bills and bank
statements. A first step towards digitising them is to know **what kind of document** a photo shows, so that the
photo can be routed to the right extraction or filing step. This project asks two questions:

1. **Which model classifies document types best from their visual layout**, and what do the image-processing
   techniques taught in the course (augmentation, filtering, edges, morphology, homography, histogram equalisation,
   thresholding) add to it?
2. **Does a model trained on synthetic documents work on real Cambodian documents?** If not, what does it take to
   make it work?

Large public document datasets have little Cambodian material and are mostly made of non-business classes. We
therefore train on a large **synthetic** business-document corpus. We built our own **Cambodian test set** of 258
documents from about 190 shops, banks, utilities and institutions. The gap between the two datasets is the
central theme of this report.

**Contributions.**
- A leak-free synthetic benchmark: 8 classes, 9,600 pages, split by issuing company. We compare five classifiers,
  from hand-crafted features to a document transformer.
- An augmentation ablation and a preprocessing ablation. Both are measured on synthetic pages *and* on real
  Cambodian photos.
- A labeled Cambodian set with `source`, `subtype` and `printed_title` annotations, evaluated with source-grouped
  cross-validation.
- A diagnosis of why the first fine-tuning attempt failed, and a corrected recipe that raises strict accuracy from
  36 % to 92 %.
- An image + OCR text fusion, with a **"form vs title"** analysis of where layout and printed words disagree.
- A Gradio demo comparing ResNet-50 (with Grad-CAM) and DiT, with OCR and fusion.

---

## 2. Related work

- **Document image classification.** Most work uses RVL-CDIP [1], 400k scanned pages in 16 classes. It is
  dominated by letters, forms and memos and contains few business documents.
- **CNNs and transformers.** ImageNet-pretrained CNNs such as ResNet [2] and EfficientNet [3] transfer well to
  documents. DiT [4] is a ViT pretrained with self-supervision on 42M document images and is a strong image-only
  baseline.
- **Multimodal models.** LayoutLM-style models [5] add OCR text and its positions. We deliberately keep to a
  lighter **late fusion** of an image model and a bag-of-n-grams text model.
- **Classical features.** ORB [6] (FAST keypoints with rotated BRIEF descriptors) inside a bag-of-visual-words
  pipeline is a classical baseline.
- **Explanations.** Grad-CAM [7] shows which image regions drive a CNN's prediction.
- **OCR.** We use Tesseract [8] with its Khmer language data.

---

## 3. Data

### 3.1 Synthetic training data (sinabis)

*sinabis-1m-synthetic-pdf* [9] (CC BY 4.0) has about 1M PDFs of 20 document types issued by 1,777 fictional
companies. The pages come in many visual designs, 24 languages, and about 36 % are rendered as simulated scans.

From archive part 01 (150,801 PDFs) we kept the 123,703 whose metadata matched our eight classes. We sampled
**1,200 documents per class** and rendered page 1 of each at 2× resolution. Each page was then downscaled
(Lanczos) to a 512-px long side in 8-bit grayscale.

**Leak-free split.** Templates repeat within a company, so a random split would let a model recognise a company
rather than a document type. A greedy algorithm assigns whole issuers to splits (largest first, each to the split
whose per-class quota it fills best). This gives a 70/15/15 split with **no issuer shared** between splits.

| | train | val | test |
|---|---|---|---|
| pages | 6,668 | 1,467 | 1,465 |
| issuers | 1,062 | 225 | 225 |

- Per class: 798–840 train pages and 180–201 each for val and test.
- 35.5 % of pages are scan-simulated.
- Languages: English 7,487, Chinese 437, Japanese 382, German 211 and others.

> *Figure 1 — `artifacts/figures/dataset_samples.png`: four test pages per class.*

### 3.2 The Cambodian set (built by the group)

The group collected **258 documents**:
- phone photos of paper documents;
- screenshots and digital files, mostly bank statements, certificates and some receipts.

Each document has a row in `labels.csv` with these columns:
- `label`;
- `subtype`: electricity or water, for utility bills;
- `source`: the shop or institution;
- `printed_title`: what the document calls itself;
- `ambiguous`: a flag for documents that don't clearly fit one class;
- notes.

**Labeling rule: label by appearance, not by the printed word.**
- A *receipt* is a narrow slip handed over at payment, without billing addresses.
- An *invoice* is an A4/A5 page with seller and buyer details and an itemised table.
- Most Cambodian invoices are **A5 invoice-book pads**: a small ruled table, often handwritten, that calls itself
  an invoice. They are labeled invoice.

| Class | Photos | Ambiguous | Sources |
|---|---|---|---|
| invoice | 117 | 8 | 106 |
| receipt | 75 | 0 | 44 |
| utility bill | 23 (19 electricity, 4 water) | 0 | 7 |
| certificate | 21 | 0 | 19 |
| bank statement | 10 | 1 | 8 |
| delivery note | 6 | 2 | 4 |
| quote | 5 | 0 | 5 |
| credit note | 1 | 0 | 1 |
| **total** | **258** | **11** | **≈190** |

The set is very imbalanced: **invoices and receipts are 74 % of it**, and credit note has a single example. We
therefore report **macro-F1** next to accuracy throughout.

**Privacy.** Personal data is blurred in a redacted copy of the photos (`tools/redact.py`). For the experiments in
§5.4–5.6 we trained on the **unredacted** copy, because redaction hides exactly the text the OCR model needs. The
safeguards are described in §8.

---

## 4. Methods

### 4.1 Image classifiers

| Model | Parameters | Initialisation | Learning rate |
|---|---|---|---|
| ORB-BoVW + linear SVM | 72.7k | — | — |
| SimpleCNN | 0.39M | from scratch | 1e-3 |
| ResNet-50 [2] | 23.5M | ImageNet | 1e-4 |
| EfficientNet-B0 [3] | 4.0M | ImageNet | 1e-4 |
| DiT-base [4] | 85.8M | `microsoft/dit-base` | 5e-5 |

**ORB-BoVW.**
1. Detect 500 ORB keypoints per page.
2. Build a 256-word visual vocabulary with mini-batch k-means on up to 200k training descriptors.
3. Describe each page by its histogram of visual words.
4. Classify with a linear SVM (C = 1).

This is a purely orderless, hand-crafted representation: it counts *which* patches occur, not *where*.

**Deep models.**
- **Input:** each page is resized to 224×224 (bilinear) with a new 8-way head.
- **Training:** AdamW (weight decay 0.05), cosine schedule, mixed precision, batch 32, up to 15 epochs.
- **Model selection:** early stopping on validation macro-F1 (patience 3). The epoch with the best validation
  macro-F1 is kept.
- **Best model:** chosen on synthetic **validation** macro-F1 only. That is `resnet50_photo`; the synthetic test
  set and the Cambodian photos never influence the choice.

### 4.2 Augmentation presets

| Preset | What it does |
|---|---|
| `none` | resize and normalise only |
| `light` | small affine (±3°, 2 % shift, 0.95–1.05 scale, 3° shear) + brightness/contrast ±20 % |
| `photo` | simulates a phone photo: a random grey "desk" border (p = 0.5), perspective (distortion 0.2, p = 0.7), rotation ±10°, a shadow gradient, brightness/contrast ±30 %, Gaussian blur, sensor noise and JPEG compression at quality 30–90 |

There are no flips: a mirrored document isn't a document. All five main models use `photo`. ResNet-50 is also
trained with `none` and `light` for the ablation.

### 4.3 Photo preprocessing chain

For real photos, an optional chain removes the background and the tilt:
1. grayscale;
2. median and Gaussian filtering;
3. Canny edges;
4. dilation, which closes gaps in the page border;
5. the largest 4-corner contour;
6. a homography warp to a flat page;
7. CLAHE;
8. adaptive thresholding.

If no 4-corner contour covers at least 20 % of the image, the chain keeps the uncorrected photo, so it never crops
the wrong region. Three variants are compared:
- `none`;
- `warp`: steps 1–6;
- `warp_binarize`: steps 1–8.

Every output is scaled to a 512-px long side to match the training pages.

> *Figure 2 — `preprocess_chain.png`: one (redacted) photo through every step.
> Figure 3 — `augmentation_presets.png`: six draws per preset.*

### 4.4 Cambodian evaluation protocol

All Cambodian numbers come from **5-fold cross-validation grouped by source within each class**:
- All photos of a given shop or issuer fall in the same fold, so a model is never tested on a template it was
  trained on.
- Every in-scope photo is tested exactly once, so results are pooled over all 258 photos. The per-fold
  mean ± std is reported as well.
- Classes with fewer than 5 photos (credit note) are test-only.
- Each fold trains on all non-ambiguous photos outside its test set: 189–202 training photos and 46–59 test
  photos per fold.

**Metrics.**
- **strict accuracy:** all 8 classes;
- **macro-F1:** the headline metric, given the imbalance;
- **merged accuracy:** invoice and receipt counted as one class, since by layout these are the hardest to tell
  apart;
- **accuracy excluding ambiguous photos;**
- **utility-bill accuracy by subtype** (electricity, water).

### 4.5 Fine-tuning on Cambodian photos

**First attempt.** Per fold, we fine-tuned on at most 8 photos per class (about 45 photos) with batch 16, lr 1e-5
and 5 epochs. That is roughly **15 weight updates**. The training loss ended near 2.7, *above* chance
(ln 8 ≈ 2.08), so the model had barely moved.

**Revised recipe (`r1`).** It fixes three things. Its settings were fixed per model before any fold was scored and
are identical in every fold: there is no inner validation and no hidden tuning.
1. **Enough updates.** 10 epochs × 40 batches of 16 = **400 updates**, independent of fold size. The learning
   rate is 1e-4 for ResNet-50 and 3e-5 for DiT, since transformers are more fragile.
2. **Class balance.** A `WeightedRandomSampler` gives every Cambodian class present the same share of each batch,
   so 117 invoices cannot swamp 5 quotes.
3. **No forgetting.** Half of every batch comes from a fixed sample of 150 synthetic training pages per class.
   The model keeps seeing clean layouts of all eight classes while it adapts to real photos.

Both models start from their synthetic `photo` runs and keep `photo` augmentation on. Training loss now falls well
below chance: DiT folds end at 0.10–0.14 and ResNet-50 at about 0.02.

The success bar was fixed in advance: beat zero-shot on the same folds in both strict accuracy and macro-F1. Only
one recipe was needed, and both models passed.

**Demo models.** The same recipe is trained once more on all 247 non-ambiguous photos
(`cambodia_final_resnet50`, `cambodia_final_dit_base`). These models have seen every labeled photo, so **no
reported number comes from them**.

### 4.6 OCR text model and late fusion

- **OCR:** Tesseract with `eng+khm` and automatic page segmentation (`--psm 3`), run on the perspective-corrected
  page with its long side capped at 2,400 px.
- **Privacy step:** all ASCII and Khmer digits are **stripped** before the text reaches the model, so phone and
  account numbers never enter its vocabulary.
- **Text classifier:** TF-IDF over word 1–2-grams and character 3–5-grams (sublinear TF), feeding a logistic
  regression with C = 4.
- **Training text:** the PDFs' embedded synthetic text. For the Cambodian folds, the OCR text of that fold's
  training photos is added with sample weight 5.
- **Late fusion:** `p = w · p_image + (1 − w) · p_text`. The weight w is taken from {0, 0.1, …, 1} to maximise
  macro-F1, with ties going to the larger w.
- **No leakage in w:** for the Cambodian folds, **w for fold k is tuned only on the other four folds'**
  predictions (leave-one-fold-out), so the fused score never sees its own test labels.
- **Demo:** uses one w per image model, tuned on all out-of-fold predictions.

### 4.7 Explainability and demo

**Grad-CAM** [7] is computed on the last convolutional block of the CNNs. DiT has no convolutional feature map, so
the demo shows a note instead.

The **Gradio demo** (`app.py`) shows, for each upload:
- the corrected page;
- the top-3 classes of the selected image model (ResNet-50 or DiT, from a dropdown);
- the Grad-CAM map;
- the top-3 classes of the OCR text model;
- the top-3 classes of the fusion.

OCR runs once per upload, so switching models is instant. If Tesseract is missing, the demo runs image-only.

---

## 5. Experiments and results

### 5.1 Synthetic benchmark

Test split, unseen issuers, n = 1,465. Training time is on a Colab T4; inference is one image at a time.

| Model | Val macro-F1 | Test acc. | Test macro-F1 | Train (min) | ms / image |
|---|---|---|---|---|---|
| ORB-BoVW + SVM | 0.757 | 0.777 | 0.775 | 6.2 (CPU) | 36.4 (CPU) |
| SimpleCNN | 0.910 | 0.921 | 0.919 | 36.1 | 1.1 |
| **ResNet-50** | **0.990** | **0.988** | **0.988** | 36.1 | 6.2 |
| EfficientNet-B0 | 0.981 | 0.974 | 0.974 | 21.9 | 8.7 |
| DiT-base | 0.981 | 0.983 | 0.983 | 28.5 | 15.9 |

Per-class test F1:

| | inv | rec | util | bank | quote | credit | deliv | cert |
|---|---|---|---|---|---|---|---|---|
| ORB | 0.55 | 0.99 | 1.00 | 0.90 | 0.56 | 0.58 | 0.63 | 1.00 |
| SimpleCNN | 0.75 | 1.00 | 1.00 | 0.99 | 0.83 | 0.86 | 0.93 | 1.00 |
| ResNet-50 | 0.96 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 1.00 | 1.00 |
| EfficientNet-B0 | 0.90 | 1.00 | 1.00 | 1.00 | 0.96 | 0.93 | 1.00 | 1.00 |
| DiT | 0.93 | 1.00 | 1.00 | 1.00 | 0.98 | 0.95 | 1.00 | 1.00 |

**Observations.**
- **Some classes are easy for every model.** Receipts, utility bills and certificates have distinctive shapes:
  a narrow slip, a form with meter boxes, a landscape award page.
- **The other errors fall between look-alike table documents.** Invoice, quote, credit note and delivery note
  share the same header-plus-itemised-table layout. ResNet-50's 17 errors are mostly invoices predicted as credit
  notes (8) or quotes (3), and credit notes or quotes predicted as invoices (5). Their titles differ, but a title
  is barely legible at 224 px.
- **ORB-BoVW reaches 77.7 %.** Orderless keypoint statistics separate page *shapes* but not table *arrangements*.
  Spatially aware learned features add about 21 points.
- **Transfer learning adds about 7 points over the same kind of network trained from scratch.** The deep models
  rank ResNet-50 > DiT > EfficientNet-B0 ≫ SimpleCNN, but the top three are within 1.4 points of each other.
  ResNet-50 is both the most accurate and 2.5× faster than DiT.

> *Figure 4 — `model_comparison.png`; Figure 5 — `confusion_synthetic.png`.*

### 5.2 Augmentation ablation (ResNet-50)

| Preset | Synthetic test acc. | Synthetic test macro-F1 | Cambodian strict acc. (zero-shot, `warp`) | Cambodian macro-F1 | Cambodian merged acc. |
|---|---|---|---|---|---|
| `none` | 0.988 | 0.987 | 0.124 | 0.098 | 0.357 |
| `light` | 0.992 | 0.992 | 0.252 | 0.132 | 0.694 |
| `photo` | 0.988 | 0.988 | **0.364** | **0.220** | **0.818** |

**This is the clearest image-processing result of the project.**
- **On synthetic test pages the three presets are indistinguishable** (±0.4 points). The synthetic test set looks
  like the training set, so it cannot reveal robustness.
- **On real photos, simulated phone conditions triple strict accuracy** (12.4 % → 36.4 %). They also raise
  merged accuracy from 36 % to 82 %.
- **Validating on in-distribution data alone would have picked the wrong model.** `light` has the highest
  validation score.

### 5.3 Zero-shot on Cambodian documents, and the preprocessing ablation

Zero-shot strict accuracy for every model and preprocessing variant (n = 258):

| Model | `none` | `warp` | `warp_binarize` |
|---|---|---|---|
| ORB-BoVW | 0.229 | 0.233 | 0.229 |
| SimpleCNN | 0.244 | 0.264 | 0.240 |
| ResNet-50 (`photo`) | 0.360 | **0.364** | 0.341 |
| EfficientNet-B0 | 0.295 | 0.298 | 0.275 |
| DiT | 0.345 | 0.345 | 0.322 |
| ResNet-50 (`none`) | 0.078 | 0.124 | 0.267 |
| ResNet-50 (`light`) | 0.178 | 0.252 | 0.287 |

Macro-F1 follows the same order; the best is 0.220, for ResNet-50 `photo` with `warp`. The full grid is in the
appendix.

**Every model fails on real documents.** The best reaches 36 % strict accuracy, against 99 % on synthetic pages.

**The errors are not random: predictions collapse onto "receipt".**
- Zero-shot ResNet-50 calls most invoices receipts. On the earlier 184-photo set, it called all 117 invoices
  receipts. That is why *merged* accuracy (0.818) is far above
  *strict* accuracy (0.364).
- **Cambodian invoice pads look like receipts:** a small ruled table on a narrow page, with no seller or buyer
  blocks.
- Every model scores **0 % on utility bills** zero-shot. EDC and PPWSA bills look like nothing in sinabis.
- **Certificates are the one class that transfers.** Most are digital files, so they resemble the clean synthetic
  pages.

**Preprocessing barely matters, and the reason is a finding in itself.**
- The page detector found a page outline in only **30 of 258** photos.
- We checked the photos with no page found by eye (on the earlier 184-photo set). About 169 of 178 were correct
  fallbacks: the page fills the frame (handheld close-ups of invoice pads), or the image is a screenshot or a
  digital file. Only about 9 were real misses: a crumpled bill, or a page edge leaving the frame.
- **The group's photos are already tightly framed,** so perspective correction has little to correct, and `warp`
  ≈ `none`.
- **Binarisation helps only the models trained without photo augmentation** (ResNet-50 `none`: 0.078 → 0.267). It
  removes the lighting and colour differences they never learned to ignore. It slightly hurts every `photo` model.
- **Robustness belongs in training (augmentation) rather than at test time (preprocessing).**

### 5.4 Fine-tuning on Cambodian photos

**First attempt** (§4.5), re-run on the 258 photos with the original fold plan (≤ 8 training photos per class):

| | Strict accuracy | Macro-F1 | Merged accuracy |
|---|---|---|---|
| zero-shot | 0.372 ± 0.006 | 0.203 ± 0.026 | 0.928 ± 0.020 |
| first few-shot | 0.315 ± 0.008 | 0.261 ± 0.035 | 0.774 ± 0.022 |

About 15 updates at lr 1e-5 nudged the model away from "receipt" just enough to *lose* accuracy, without learning
the new classes.

**Revised recipe `r1`.** Pooled over all 258 photos, with the per-fold mean ± std in brackets:

| Model | Setting | Strict accuracy | Macro-F1 | Merged | Excl. ambiguous | Electricity | Water |
|---|---|---|---|---|---|---|---|
| ResNet-50 | zero-shot | 0.364 (0.36 ± 0.05) | 0.220 (0.24 ± 0.02) | 0.818 | 0.381 | 0/19 | 0/4 |
| ResNet-50 | **fine-tuned r1** | **0.915 (0.92 ± 0.04)** | **0.578 (0.65 ± 0.08)** | 0.919 | 0.927 | **19/19** | 2/4 |
| DiT | zero-shot | 0.345 (0.35 ± 0.05) | 0.182 (0.21 ± 0.04) | 0.725 | 0.360 | 0/19 | 0/4 |
| DiT | **fine-tuned r1** | **0.888 (0.89 ± 0.04)** | **0.563 (0.62 ± 0.03)** | 0.903 | 0.891 | 18/19 | 2/4 |

**Both models pass the success bar by a wide margin**, gaining 50–55 points of strict accuracy. Every fold
improved: ResNet-50 ranges 0.86–0.96 per fold, DiT 0.84–0.93.

Per class, the fine-tuned models get these photos right:

| | inv | rec | util | cert | bank | deliv | quote | credit |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 114/117 | 74/75 | 21/23 | 20/21 | 6/10 | 1/6 | 0/5 | 0/1 |
| DiT | 109/117 | 74/75 | 20/23 | 20/21 | 5/10 | 1/6 | 0/5 | 0/1 |

**Where the gains come from.**
- **The classes with enough photos are now nearly solved.** Invoices, receipts, utility bills and certificates
  are at 91–99 %.
- **Invoice pads and receipts are separated** even though both are small ruled slips.
- **Electricity bills go from 0 % to 100 %** with ResNet-50. Seven sources is enough to learn the layout.

**Where it still fails.**
- **The small classes are not learned.** Quotes are 0/5, delivery notes 1/6 and the credit note 0/1.
  - ResNet-50 calls 5 of 6 delivery notes invoices. They share the itemised-table layout, and their few training
    examples cannot outweigh 117 invoices.
  - Bank statements are 6/10 correct; three are confused with delivery notes.
- **The pooled macro-F1 (0.578) is lower than the per-fold mean (0.648).** In the pooled count a class like quote
  is wrong in every fold.

**Between the two models,** ResNet-50 is ahead by 2.7 points of accuracy. DiT's extra errors are mostly invoices
predicted as receipts (4) or delivery notes (3).

> *Figure 6 — confusion matrices of the fine-tuned models (notebook 04, §8).*

### 5.5 OCR text model and fusion

**On synthetic pages,** text alone is much weaker than layout:

| Method (sinabis test, n = 800) | Accuracy | Macro-F1 |
|---|---|---|
| image (ResNet-50) | 0.993 | 0.992 |
| text, embedded PDF text | 0.679 | 0.729 |
| text, Tesseract OCR | 0.684 | 0.679 |
| fusion (w = 0.7) | **0.994** | **0.994** |

- Synthetic pages are multilingual, and many carry no clear title.
- Fusion adds only 0.1 points, because the image model is already near-perfect.

**On Cambodian photos, text matters much more.**
- With synthetic training text only, the text model scores 0.465 strict accuracy (macro-F1 0.329). That already
  beats every zero-shot image model.
- Fused with zero-shot ResNet-50, it adds almost nothing (0.368).

**After adding the fold's Cambodian OCR to training** (same folds as §5.4, fusion weight tuned leave-one-fold-out):

| Image model | Method | Strict accuracy | Macro-F1 | Merged | Electricity | Water |
|---|---|---|---|---|---|---|
| ResNet-50 | image | **0.915** (0.92 ± 0.04) | 0.578 (0.65 ± 0.08) | 0.919 | **1.00** | 0.50 |
| | text (OCR) | 0.880 (0.88 ± 0.07) | **0.671** (0.69 ± 0.09) | 0.903 | 0.58 | 0.00 |
| | fusion (w = 0.2) | 0.895 (0.90 ± 0.07) | 0.655 (0.68 ± 0.09) | 0.907 | 0.63 | 0.25 |
| DiT | image | 0.888 (0.89 ± 0.04) | 0.563 (0.62 ± 0.03) | 0.903 | 0.95 | 0.50 |
| | text (OCR) | 0.880 (0.88 ± 0.07) | **0.671** (0.69 ± 0.09) | 0.903 | 0.58 | 0.00 |
| | fusion (w = 0.2) | **0.895** (0.90 ± 0.07) | **0.670** (0.70 ± 0.09) | 0.907 | 0.63 | 0.25 |

(The text rows are the same model, scored on the same photos, for both image models.)

**No single method wins both metrics.**
- **Image alone (ResNet-50) gets the most photos right.**
- **Text gets the rare classes right.** "Quotation", "Delivery Note" and "Statement" are readable words, while
  1–10 photos are not enough to learn those layouts. Text therefore gives the best macro-F1, 9 points above the
  image model.
- **Fusion falls in between.**
  - For ResNet-50 it trades 2 points of accuracy (about 5 photos) for 8 points of macro-F1.
  - For DiT it improves both: +0.7 accuracy and +10.7 macro-F1. DiT + text is the most balanced system overall.
- **The tuned image weight is low: 0.2,** chosen in 9 of 10 leave-one-fold-out runs. Macro-F1 rewards the small
  classes, where text is strong.
- **Text varies more between folds** (accuracy std 0.07 against 0.04 for the image model). OCR quality depends on
  the shop's print, handwriting and lighting.

### 5.6 Form versus title

Text costs accuracy on exactly one kind of photo. We compared each document's label (assigned by appearance) with
the class its `printed_title` names. **43 of 258 photos (17 %) call themselves something else:**

| True class (by appearance) | Printed title | Photos |
|---|---|---|
| receipt | "Invoice", "Tax Invoice", "Commercial Invoice", វិក្កយបត្រ | 31 |
| utility bill (EDC electricity) | វិក្កយបត្រ ("invoice") | 11 |
| invoice | "Cash Receipt" | 1 |

**In Cambodia, "invoice" is the default title for almost any payment slip.**
- Café, restaurant and supermarket receipts print "Tax Invoice" because of VAT rules.
- EDC prints វិក្កយបត្រ on its electricity bills.

**The two models follow different cues on these photos.**
- **The text model follows the title.** In the zero-shot analysis it followed the title on 39 of the 43 photos.
- **The image model follows the form.** Fine-tuned ResNet-50 gets all 19 electricity bills right; the text model
  gets 11.

This also explains the fusion's drop on electricity bills (1.00 → 0.63). At w = 0.2 the text model overrules the
image model.

**Takeaway:** a document's *form* and its *name* are different signals, and for Cambodian documents they disagree
often enough to matter. Image and text are complementary, not redundant. A fusion that knows which to trust per
class (e.g. per-class weights, or a small stacking classifier) is the natural next step.

### 5.7 Grad-CAM

> *Figure 7 — `gradcam.png` (notebook 05; regenerate with the fine-tuned ResNet-50 and **redacted** photos only).*

In the demo, the zero-shot (synthetic-only) ResNet-50 often did not look at the page structure on Cambodian
photos. This matches the collapse onto "receipt".

*[To fill in after re-running notebook 05. Describe:*
- *where the synthetic model looks on synthetic test pages;*
- *where it looks zero-shot on Cambodian photos;*
- *one or two examples from the fine-tuned model.*

*The point to check: does the fine-tuned model now look at the invoice pad's ruled table and header, or at
incidental cues such as the image border or screenshot UI (see §6, threats to validity)?]*

---

## 6. Discussion

**Should we have trained from scratch on the Cambodian photos?** No. SimpleCNN, trained from scratch on 6,668
clean pages, was already the weakest deep model. With 247 photos, 1 credit note and 5 quotes, a model trained
from scratch would memorise shops rather than learn document types. Fine-tuning a pretrained model kept what it
had learned about documents and only had to adapt to the new domain. The first attempt failed because it barely
trained, not because fine-tuning was the wrong approach.

**Synthetic data is a good start but not enough by itself.** Synthetic pages taught the models what eight classes
look like, at a level that survives on real digital files (certificates). They did not prepare the models for:
- Cambodian document conventions: invoice pads, EDC bills;
- handwriting;
- real photo conditions.

About 200 labeled real photos closed most of that gap. Collecting a small, well-annotated local set was the most
valuable effort in the project.

**Synthetic validation scores did not predict real-world performance.**
- `light` augmentation has the best synthetic validation score but less than half the Cambodian accuracy of
  `photo`.
- The three pretrained models are within 1.4 points of each other on synthetic test pages, but 6.6 points apart
  zero-shot (0.298–0.364).

Any document classifier meant for real use needs a real test set.

**Threats to validity.**
- **Small and imbalanced data.** Several per-class figures rest on 1–10 photos, and the per-fold std (4–9 points)
  is large. Differences of 1–3 points between ResNet-50 and DiT, or image and fusion, are within that noise.
- **Possible source shortcuts.** Many receipts are digital (PNG) files from cafés, while most invoices are phone
  photos of pads. The model could partly learn "digital vs. photo" rather than "receipt vs. invoice". Source
  grouping prevents template leakage, but not this. Grad-CAM inspection (§5.7) and new photos taken the same way
  for both classes would test it.
- **The fusion weight and the recipe were fixed or tuned without test-fold labels.** But the photo set itself was
  grown while we developed (184 → 258 photos), and the first fine-tuning attempt was examined before the second
  recipe was designed. The report lists both attempts.
- **The demo models have seen every labeled photo.** Correct demo predictions on those photos are not evidence. We
  demo on new photos only.

---

## 7. Limitations and future work

**Limitations**
- **Rare classes are not solved.** Quote (5 photos), delivery note (6) and credit note (1) are almost never
  predicted correctly by the image model. Text helps them, but not reliably.
- **Water bills:** 4 photos, at best 2 correct.
- **Invoice pads and receipts are hard to tell apart by layout alone.** Their separation partly relies on
  fine-tuning on very similar photos.
- **OCR is slow on a CPU** (seconds per photo) and degrades on handwriting and on low-quality Khmer print.
- **Page detection rarely triggers** because the photos are tightly framed. On wide shots with a background it is
  untested at scale.
- **Grad-CAM is not available for DiT.**

**Future work**
- More photos for the rare classes, ideally 20+ per class from different shops.
- Per-class or learned fusion (stacking) so that layout overrides the title for EDC bills and "Tax Invoice"
  receipts.
- Layout-aware multimodal models (LayoutLMv3-style) once there is enough Cambodian data.
- An attention-rollout explanation for DiT.

---

## 8. Ethics and privacy

The Cambodian documents contain names, phone numbers, account numbers and addresses. We handled them as follows:
- **Redacted copy.** Every photo has a redacted, metadata-free copy, made with `tools/redact.py`. Only redacted
  photos appear in this report, the slides and the figures.
- **Training on the unredacted copy.** Redaction hides the text that OCR needs, so the experiments in §5.4–5.6 used
  the unredacted copy, with these safeguards:
  - digits are stripped from all OCR text before the text model sees it;
  - the OCR cache, the Cambodian text model and the fine-tuned weights stay in the group's private Drive. They are
    excluded from git and never shared;
  - the demo runs locally, without a public link.
- **The fine-tuned weights may still memorise visual details** of training photos. They are not released.

---

## 9. Conclusion

- **Synthetic data trains strong layout classifiers.** ResNet-50 reaches 98.8 % on unseen synthetic issuers, and
  learned, spatially aware features beat an ORB bag-of-words by 21 points.
- **Synthetic scores say little about real documents.** All models fall to 23–36 % on Cambodian documents.
- **Phone-photo augmentation was the most useful image-processing technique** (×3 real accuracy). Test-time page
  correction mattered little, because the photos were already well framed.
- **A properly designed fine-tune** (enough updates, class-balanced sampling and mixed-in synthetic pages, applied
  to about 200 local photos) raised real-world strict accuracy to **91.5 %**.
- **OCR complements the image model rather than replacing it.** It is best on the rare classes, but it follows
  printed titles that, for 17 % of Cambodian documents, contradict what the document is.
- **Layout and text answer different questions,** and a practical Cambodian document classifier needs both.

---

## References

[1] A. W. Harley, A. Ufkes, K. G. Derpanis. *Evaluation of Deep Convolutional Nets for Document Image
Classification and Retrieval.* ICDAR 2015.
[2] K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
[3] M. Tan, Q. V. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
[4] J. Li, Y. Xu, T. Lv, L. Cui, C. Zhang, F. Wei. *DiT: Self-supervised Pre-training for Document Image
Transformer.* ACM MM 2022.
[5] Y. Xu, M. Li, L. Cui, S. Huang, F. Wei, M. Zhou. *LayoutLM: Pre-training of Text and Layout for Document Image
Understanding.* KDD 2020.
[6] E. Rublee, V. Rabaud, K. Konolige, G. Bradski. *ORB: An Efficient Alternative to SIFT or SURF.* ICCV 2011.
[7] R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.*
ICCV 2017.
[8] R. Smith. *An Overview of the Tesseract OCR Engine.* ICDAR 2007.
[9] sinabis-group. *sinabis-1m-synthetic-pdf.* Hugging Face dataset, CC BY 4.0.
https://huggingface.co/datasets/sinabis-group/sinabis-1m-synthetic-pdf

---

## Appendix

### A. Full zero-shot grid (Cambodian, n = 258)

| Run | Variant | Strict acc. | Macro-F1 | Merged | Excl. ambiguous |
|---|---|---|---|---|---|
| orb_bovw | none / warp / warp_binarize | 0.229 / 0.233 / 0.229 | 0.115 / 0.119 / 0.114 | 0.550 / 0.516 / 0.628 | 0.239 / 0.243 / 0.239 |
| simplecnn_photo | none / warp / warp_binarize | 0.244 / 0.264 / 0.240 | 0.133 / 0.137 / 0.076 | 0.694 / 0.709 / 0.690 | 0.255 / 0.275 / 0.251 |
| resnet50_photo | none / warp / warp_binarize | 0.360 / 0.364 / 0.341 | 0.220 / 0.220 / 0.171 | 0.818 / 0.818 / 0.795 | 0.377 / 0.381 / 0.356 |
| efficientnet_b0_photo | none / warp / warp_binarize | 0.295 / 0.298 / 0.275 | 0.227 / 0.228 / 0.157 | 0.477 / 0.481 / 0.585 | 0.308 / 0.312 / 0.287 |
| dit_base_photo | none / warp / warp_binarize | 0.345 / 0.345 / 0.322 | 0.182 / 0.182 / 0.156 | 0.725 / 0.725 / 0.771 | 0.360 / 0.360 / 0.336 |
| resnet50_none | none / warp / warp_binarize | 0.078 / 0.124 / 0.267 | 0.084 / 0.098 / 0.075 | 0.329 / 0.357 / 0.686 | 0.077 / 0.126 / 0.279 |
| resnet50_light | none / warp / warp_binarize | 0.178 / 0.252 / 0.287 | 0.115 / 0.132 / 0.123 | 0.655 / 0.694 / 0.740 | 0.186 / 0.263 / 0.300 |

### B. Per-fold results of the fine-tune (strict accuracy / macro-F1)

| Fold (test photos) | ResNet-50 zero-shot | ResNet-50 r1 | DiT zero-shot | DiT r1 |
|---|---|---|---|---|
| 0 (57) | 0.439 / 0.258 | 0.860 / 0.591 | 0.386 / 0.157 | 0.895 / 0.617 |
| 1 (49) | 0.347 / 0.247 | 0.898 / 0.573 | 0.327 / 0.221 | 0.837 / 0.600 |
| 2 (59) | 0.305 / 0.277 | 0.932 / 0.661 | 0.271 / 0.215 | 0.881 / 0.604 |
| 3 (47) | 0.362 / 0.213 | 0.936 / 0.640 | 0.362 / 0.217 | 0.894 / 0.623 |
| 4 (46) | 0.370 / 0.229 | 0.957 / 0.774 | 0.391 / 0.255 | 0.935 / 0.663 |

Fusion weights per fold (leave-one-fold-out): ResNet-50 {0.2, 0.4, 0.2, 0.2, 0.2}, DiT {0.3, 0.2, 0.2, 0.2,
0.2}. Demo weight: 0.2 for both.

### C. History: the first few-shot attempt on the earlier 184-photo set

When the Cambodian set had 184 photos, the first few-shot recipe (§4.5) scored 0.099 ± 0.020 strict accuracy
(macro-F1 0.184), against 0.075 ± 0.006 zero-shot. It used the original fold plan and an earlier version of the
labels, so it is **not comparable** with §5.4. We keep it only to document every attempt.

### D. Reproducibility

The code is a shared `src/docclf` package plus numbered Colab notebooks:

| Notebook | Content |
|---|---|
| 01 | build the dataset |
| 02 | ORB baseline |
| 03 | deep models |
| 04 | Cambodian evaluation and fine-tuning |
| 05 | figures and Grad-CAM |
| 06 | OCR and fusion |

- Every notebook saves its outputs to Drive and resumes after a disconnect.
- Cached Cambodian results are invalidated automatically when `labels.csv` changes (via a label fingerprint).
- Seeds are fixed throughout.
- A smoke mode (`DOCCLF_SMOKE=1`) runs every notebook on tiny data on a CPU.
- Unit tests (`pytest`, 19 tests) cover the issuer split, the Cambodian label parsing and folds, and the text
  model's digit stripping and leave-one-fold-out fusion.
