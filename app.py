"""Gradio demo: upload a photo of a business document, get its type.

What the demo shows, step by step:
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

    def predict(self, img, label: str, text: str | None = None) -> DemoResult:
        """Classify one photo with the model behind `label`; `text` is its OCR text from `read_text`, if any."""
        spec, model = self.specs[label], self.models[label]
        page = prepare_photo(_to_photo(img), self.variant)     # corrected page at the training-page scale
        x = self.transforms[label](page).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p_img = torch.softmax(model(x).float(), dim=1)[0].cpu().numpy()

        cam = None
        if spec.model_name != "dit_base":
            cam = gradcam_overlay(model, spec.model_name, x, page, int(p_img.argmax()))

        text_probs = fused_probs = None
        if self.has_text and text is not None:
            from docclf.text_model import fuse
            p_txt = self.text_model.predict_proba([text])[0]
            text_probs, fused_probs = _as_dict(p_txt), _as_dict(fuse(p_img, p_txt, self.weight(label)))
        return DemoResult(page, _as_dict(p_img), cam, text_probs, fused_probs)


def build_ui(predictor: Predictor):
    """The Gradio page: model dropdown, one upload, the corrected page, the labels and the heat map."""
    import gradio as gr

    first = predictor.labels[0]
    with gr.Blocks(title="Business document classifier") as demo:
        gr.Markdown("## Business document classifier\nUpload a photo or scan of an invoice, receipt, utility bill, "
                    "bank statement, quote, credit note, delivery note or certificate.")
        choice = gr.Dropdown(predictor.labels, value=first, label="Image model")
        ocr_text = gr.State(None)
        with gr.Row():
            upload = gr.Image(type="filepath", label="Document photo")
            page = gr.Image(type="pil", label="Corrected page (what the model sees)")
        with gr.Row():
            image_label = gr.Label(num_top_classes=3, label="Image model")
            with gr.Column():
                is_dit = predictor.specs[first].model_name == "dit_base"
                cam = gr.Image(type="pil", label="Grad-CAM: where the model looked", visible=not is_dit)
                cam_note = gr.Markdown(NO_CAM_NOTE, visible=is_dit)
        with gr.Row(visible=predictor.has_text):
            text_label = gr.Label(num_top_classes=3, label="Text model (OCR)")
            fused_label = gr.Label(num_top_classes=3, label="Fusion (image + text)")

        def show(path, label, text):
            dit = predictor.specs[label].model_name == "dit_base"
            vis = [gr.update(visible=not dit), gr.update(visible=dit)]
            fused_title = gr.update(label=f"Fusion (image weight {predictor.weight(label):.1f})")
            if path is None:
                return [None, None, gr.update(value=None, visible=not dit), vis[1], None, fused_title]
            r = predictor.predict(path, label, text)
            return [r.page, r.image_probs, gr.update(value=r.cam, visible=not dit), vis[1], r.text_probs,
                    gr.update(value=r.fused_probs, label=f"Fusion (image weight {predictor.weight(label):.1f})")]

        def on_upload(path, label):
            text = predictor.read_text(path) if path is not None else None
            return [text] + show(path, label, text)

        outputs = [page, image_label, cam, cam_note, text_label, fused_label]
        upload.change(on_upload, inputs=[upload, choice], outputs=[ocr_text] + outputs)
        choice.change(show, inputs=[upload, choice, ocr_text], outputs=outputs)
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
