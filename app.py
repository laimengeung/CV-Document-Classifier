"""Gradio demo: upload a BATCH of business-document photos, get each one's type.

What the demo shows:
0. a table with one prediction per file (fusion if available), a per-class summary and a CSV download;
   click a row to see, for that document:
1. the corrected page (page detection + perspective warp, the same preprocessing as the Cambodian evaluation);
2. the top-3 classes from the image model chosen in the dropdown: ResNet-50 or DiT, fine-tuned on the group's
   Cambodian photos (notebook 04, section 9);
3. a Grad-CAM heat map of where the model looked (CNNs only; DiT shows a note instead);
4. if an OCR text model and Tesseract are available: the text model's prediction and the image+text fusion.
   OCR runs once per upload; switching the model re-uses the text.

The fine-tuned models have seen every labeled Cambodian photo: demo them on NEW photos.

Usage (from the project root):
    python app.py                       # fine-tuned models from artifacts/runs/cambodia_final_*
    python app.py --run-dir artifacts/runs/resnet50_photo --model resnet50   # one specific run
    python app.py --share               # public link: NOT with the Cambodian text model (unredacted training text)
Before notebook 04/06 have run, it falls back to the synthetic best run and the synthetic text model.
With DOCCLF_SMOKE=1 the defaults point at artifacts/smoke/.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from docclf.config import CLASSES, artifacts_dir  # noqa: E402
from docclf.data import load_image  # noqa: E402
from docclf.gradcam import gradcam_overlay  # noqa: E402
from docclf.models import MODEL_NORM, build_model  # noqa: E402
from docclf.preprocess import prepare_photo, preprocess_photo  # noqa: E402
from docclf.train import load_best  # noqa: E402
from docclf.transforms import build_transform  # noqa: E402

FINETUNED = {"resnet50": "ResNet-50 (fine-tuned)", "dit_base": "DiT (fine-tuned)"}   # dropdown order and labels
NO_CAM_NOTE = "Grad-CAM is not available for DiT."


@dataclass
class ImageModelSpec:
    label: str        # the dropdown entry
    model_name: str   # a name for build_model
    run_dir: Path     # folder holding best.pt


@dataclass
class DemoResult:
    page: Image.Image                    # the corrected page the model saw
    image_probs: dict[str, float]        # all 8 classes
    cam: Image.Image | None              # Grad-CAM overlay (None for DiT)
    text_probs: dict | None              # OCR text model (None without text model or Tesseract)
    fused_probs: dict | None             # w * image + (1 - w) * text


def default_model_specs(art: Path) -> list[ImageModelSpec]:
    """The fine-tuned demo models that exist (ResNet-50, then DiT); if none, the synthetic best run."""
    specs = [ImageModelSpec(label, m, art / "runs" / f"cambodia_final_{m}") for m, label in FINETUNED.items()
             if (art / "runs" / f"cambodia_final_{m}" / "best.pt").exists()]
    if specs:
        return specs
    best = json.loads((art / "results" / "best_run.json").read_text())
    return [ImageModelSpec(f"{best['model']} (synthetic only)", best["model"], art / "runs" / best["run"])]


def load_fusion_weights(path: Path) -> dict[str, float]:
    """Image weight per model name from notebook 06's fusion_cambodia.json; {} if it does not exist yet."""
    return json.loads(Path(path).read_text())["weights"] if Path(path).exists() else {}


def _as_dict(p: np.ndarray) -> dict[str, float]:
    return {c: float(v) for c, v in zip(CLASSES, p)}


def _tesseract_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _to_photo(img) -> Image.Image:
    """A file path (EXIF rotation applied) or a PIL image -> upright grayscale photo."""
    if isinstance(img, (str, Path)):
        return load_image(Path(img))
    return ImageOps.exif_transpose(img).convert("L")


class Predictor:
    """Loads every image model (and optionally the text model) once; `predict` handles one upload."""

    def __init__(self, specs: list[ImageModelSpec], variant: str = "warp", text_model_path: Path | None = None,
                 fusion_w: dict[str, float] | None = None, default_w: float = 0.5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.variant, self.fusion_w, self.default_w = variant, fusion_w or {}, default_w
        # A model that cannot load (e.g. DiT offline with an empty Hugging Face cache) drops out of the dropdown
        # instead of taking the whole demo down.
        self.specs, self.models, self.transforms = {}, {}, {}
        for s in specs:
            try:
                model = load_best(build_model(s.model_name, pretrained=False), s.run_dir).to(self.device).eval()
            except Exception as e:
                print(f"WARNING: cannot load {s.label} from {s.run_dir} ({type(e).__name__}: {e}); left out")
                continue
            self.specs[s.label], self.models[s.label] = s, model
            self.transforms[s.label] = build_transform("none", train=False, norm=MODEL_NORM[s.model_name])
        if not self.models:
            raise RuntimeError("no image model could be loaded; see the warnings above")

        # The text model is optional: it needs the file from notebook 06 *and* a Tesseract installation.
        self.text_model = None
        if text_model_path is not None and Path(text_model_path).exists():
            if _tesseract_available():
                from docclf.text_model import TextClassifier
                self.text_model = TextClassifier.load(text_model_path)
            else:
                print("Tesseract not found: text model disabled")

    @property
    def labels(self) -> list[str]:
        return list(self.specs)

    @property
    def has_text(self) -> bool:
        return self.text_model is not None

    def weight(self, label: str) -> float:
        """The fusion's image weight for a dropdown entry."""
        return self.fusion_w.get(self.specs[label].model_name, self.default_w)

    def read_text(self, img) -> str | None:
        """OCR text of the photo (None without a text model, or if OCR fails). Slow: call once per upload."""
        if not self.has_text:
            return None
        from docclf.text_model import ocr_image, prepare_for_ocr
        # OCR wants resolution: the corrected page at full size (capped like notebook 06), not the 512-px input.
        try:
            return ocr_image(prepare_for_ocr(preprocess_photo(_to_photo(img), "warp")))
        except Exception as e:     # e.g. Khmer language data missing: keep the image result, skip text and fusion
            print(f"WARNING: OCR failed ({type(e).__name__}: {e}); showing the image model only")
            return None

    def predict(self, img, label: str, text: str | None = None, with_cam: bool = True) -> DemoResult:
        """Classify one photo with the model behind `label`; `text` is its OCR text from `read_text`, if any.
        `with_cam=False` skips the Grad-CAM (the batch table does not need it)."""
        spec, model = self.specs[label], self.models[label]
        page = prepare_photo(_to_photo(img), self.variant)     # corrected page at the training-page scale
        x = self.transforms[label](page).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p_img = torch.softmax(model(x).float(), dim=1)[0].cpu().numpy()

        cam = None
        if with_cam and spec.model_name != "dit_base":
            cam = gradcam_overlay(model, spec.model_name, x, page, int(p_img.argmax()))

        text_probs = fused_probs = None
        if self.has_text and text is not None:
            from docclf.text_model import fuse
            p_txt = self.text_model.predict_proba([text])[0]
            text_probs, fused_probs = _as_dict(p_txt), _as_dict(fuse(p_img, p_txt, self.weight(label)))
        return DemoResult(page, _as_dict(p_img), cam, text_probs, fused_probs)


BATCH_COLUMNS = ["File", "Prediction", "Confidence", "Top-3", "Source"]
COMPARE_COLUMNS = ["Image only", "Image-only conf.", "Same?"]   # added when the text model is on


def batch_columns(with_text: bool) -> list[str]:
    return BATCH_COLUMNS + COMPARE_COLUMNS if with_text else BATCH_COLUMNS
SUMMARY_COLUMNS = ["Class", "Documents"]


def unique_names(paths: list[str]) -> dict[str, str]:
    """Display name -> path; a repeated file name gets its position appended so every row is addressable."""
    out: dict[str, str] = {}
    for i, p in enumerate(paths, 1):
        name = Path(p).name
        out[name if name not in out else f"{name} ({i})"] = p
    return out


def _top3(probs: dict[str, float]) -> str:
    return ", ".join(f"{c} {v:.0%}" for c, v in sorted(probs.items(), key=lambda kv: -kv[1])[:3])


def result_row(name: str, r: DemoResult, with_text: bool = False) -> list:
    """One table row: the fusion's verdict when the text model ran, else the image model's.
    With the text model on, the image-only verdict is added next to it so the two can be compared."""
    probs, source = (r.fused_probs, "image + text") if r.fused_probs else (r.image_probs, "image")
    best = max(probs, key=probs.get)
    row = [name, best, f"{probs[best]:.1%}", _top3(probs), source]
    if with_text:
        img = max(r.image_probs, key=r.image_probs.get)
        row += [img, f"{r.image_probs[img]:.1%}", ("yes" if img == best else "NO") if r.fused_probs else ""]
    return row


def agreement_note(rows: list[list]) -> str:
    """'Image only and image + text agree on 7 of 9 documents' (empty without comparison columns)."""
    cmp_ = [r for r in rows if len(r) > len(BATCH_COLUMNS) and r[-1] in ("yes", "NO")]
    if not cmp_:
        return ""
    same = sum(r[-1] == "yes" for r in cmp_)
    return f"Image only vs image + text: same answer on **{same} of {len(cmp_)}** documents. Differences are marked NO."


def classify_batch(predictor: Predictor, names: dict[str, str], label: str, texts: dict[str, str | None],
                   progress=None) -> list[list]:
    """Classify every file; a file that cannot be read becomes an 'error' row and never stops the batch."""
    rows = []
    with_text = getattr(predictor, "has_text", False)
    items = list(names.items())
    for i, (name, path) in enumerate(items):
        if progress is not None:
            progress((i, len(items)), desc=f"Classifying {name}")
        try:
            rows.append(result_row(name, predictor.predict(path, label, texts.get(path), with_cam=False), with_text))
        except Exception as e:
            rows.append([name, "error", "", f"{type(e).__name__}: {e}", ""] + [""] * (len(COMPARE_COLUMNS) if with_text else 0))
    return rows


def class_counts(rows: list[list]) -> list[list]:
    """[class, count] for every class that was predicted, most frequent first (errors last)."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[row[1]] = counts.get(row[1], 0) + 1
    return sorted(counts.items(), key=lambda kv: (kv[0] == "error", -kv[1], kv[0]))


def write_csv(rows: list[list], columns: list[str] = BATCH_COLUMNS) -> str | None:
    """The results table as a CSV in a temp file (None for an empty table)."""
    if not rows:
        return None
    import csv
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", prefix="predictions_", delete=False, newline="",
                                    encoding="utf-8-sig")
    with f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    return f.name


def build_ui(predictor: Predictor):
    """The Gradio page: model dropdown, a multi-file upload, the results table with a summary and CSV export,
    and a detail view (corrected page, Grad-CAM, text/fusion) for the row you click."""
    import gradio as gr

    first = predictor.labels[0]
    with gr.Blocks(title="Business document classifier") as demo:
        gr.Markdown("## Business document classifier (batch)\nUpload many photos or scans of business documents "
                    "(invoice, receipt, utility bill, bank statement, quote, credit note, delivery note, "
                    "certificate) and get one prediction per file. Click a row to see why.")
        choice = gr.Dropdown(predictor.labels, value=first, label="Image model")
        upload = gr.File(file_count="multiple", file_types=["image"], type="filepath", label="Document photos")
        ocr_texts = gr.State({})      # path -> OCR text, computed once per upload
        with gr.Row():
            table = gr.Dataframe(headers=batch_columns(predictor.has_text), value=[], interactive=False, wrap=True, scale=3,
                                 label="Predictions (click a row for details)")
            with gr.Column(scale=1):
                summary = gr.Dataframe(headers=SUMMARY_COLUMNS, value=[], interactive=False, label="Summary")
                agree = gr.Markdown(visible=predictor.has_text)
                csv_file = gr.File(label="Download CSV", interactive=False)
        gr.Markdown("### Detail")
        with gr.Row():
            page = gr.Image(type="pil", label="Corrected page (what the model sees)")
            with gr.Column():
                is_dit = predictor.specs[first].model_name == "dit_base"
                cam = gr.Image(type="pil", label="Grad-CAM: where the model looked", visible=not is_dit)
                cam_note = gr.Markdown(NO_CAM_NOTE, visible=is_dit)
        with gr.Row():
            image_label = gr.Label(num_top_classes=3, label="Image model")
            with gr.Row(visible=predictor.has_text):
                text_label = gr.Label(num_top_classes=3, label="Text model (OCR)")
                fused_label = gr.Label(num_top_classes=3, label="Fusion (image + text)")

        def run(paths, label, texts, progress=gr.Progress()):
            rows = classify_batch(predictor, unique_names(paths or []), label, texts, progress)
            return rows, class_counts(rows), write_csv(rows, batch_columns(predictor.has_text)), agreement_note(rows)

        def on_upload(paths, label, progress=gr.Progress()):
            paths = paths or []
            texts = {p: predictor.read_text(p) for p in paths} if predictor.has_text else {}
            return [texts] + list(run(paths, label, texts, progress))

        def on_model(paths, label, texts, progress=gr.Progress()):
            dit = predictor.specs[label].model_name == "dit_base"
            return list(run(paths, label, texts, progress)) + [gr.update(visible=not dit), gr.update(visible=dit)]

        def clicked_name(table_value, evt) -> str | None:
            """File name of the clicked row: from the event's row, else from the table at the clicked index."""
            if evt is None:
                return None
            if getattr(evt, "row_value", None):
                return evt.row_value[0]
            try:
                row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                return table_value.iloc[row, 0] if hasattr(table_value, "iloc") else table_value[row][0]
            except Exception:
                return None

        def detail(paths, label, texts, table_value, evt):
            path = unique_names(paths or []).get(clicked_name(table_value, evt))
            dit = predictor.specs[label].model_name == "dit_base"
            if path is None:
                return [None, None, None, gr.update(visible=dit), None, None]
            try:
                r = predictor.predict(path, label, texts.get(path))
            except Exception as e:
                raise gr.Error(f"Cannot read {Path(path).name}: {e}")
            return [r.page, r.cam, r.image_probs, gr.update(visible=dit), r.text_probs, r.fused_probs]

        # Gradio finds the click event by its type hint; with `from __future__ import annotations` hints are strings
        # that cannot see this function's local `gr`, so the hint is set explicitly (else evt is None).
        detail.__annotations__ = {"evt": gr.SelectData}

        upload.change(on_upload, inputs=[upload, choice], outputs=[ocr_texts, table, summary, csv_file, agree])
        choice.change(on_model, inputs=[upload, choice, ocr_texts],
                      outputs=[table, summary, csv_file, agree, cam, cam_note])
        table.select(detail, inputs=[upload, choice, ocr_texts, table],
                     outputs=[page, cam, image_label, cam_note, text_label, fused_label])
    return demo


def main() -> None:
    art = artifacts_dir()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="one training run folder with best.pt (default: the fine-tuned "
                                                     "cambodia_final_* models, else the synthetic best run)")
    parser.add_argument("--model", help="model name of --run-dir (required with it)")
    parser.add_argument("--text-model", type=Path, help="text model (default: the Cambodian one from notebook 06, "
                                                        "else the synthetic one)")
    parser.add_argument("--fusion-json", type=Path, default=art / "results" / "fusion_cambodia.json")
    parser.add_argument("--variant", default="warp", help="preprocessing variant: none, warp, warp_binarize")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()

    if args.run_dir is not None:
        if args.model is None:
            parser.error("--run-dir needs --model")
        specs = [ImageModelSpec(f"{args.model} (custom run)", args.model, args.run_dir)]
    else:
        specs = default_model_specs(art)
    cam_text = art / "text" / "text_model_cambodia.joblib"
    if args.text_model is None:
        args.text_model = cam_text if cam_text.exists() else art / "text" / "text_model.joblib"
    sinabis_fusion = art / "results" / "fusion.json"
    default_w = json.loads(sinabis_fusion.read_text())["w"] if sinabis_fusion.exists() else 0.5
    if args.share and Path(args.text_model).resolve() == cam_text.resolve():
        print("WARNING: --share makes this demo public, and the Cambodian text model was trained on unredacted OCR "
              "text. Prefer running locally without --share.")

    predictor = Predictor(specs, args.variant, args.text_model, load_fusion_weights(args.fusion_json), default_w)
    print(f"models: {predictor.labels} | text model: {args.text_model if predictor.has_text else 'off'}")
    build_ui(predictor).launch(share=args.share)


if __name__ == "__main__":
    main()
