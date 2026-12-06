"""Gradio demo: upload a photo of a business document, get its type.

What the demo shows, step by step:
1. the corrected page (page detection + perspective warp, the same preprocessing as the Cambodian evaluation);
2. the top-3 classes from the best deep model;
3. a Grad-CAM heat map of where the model looked (CNNs only; skipped for DiT);
4. if an OCR text model and Tesseract are available: the text model's prediction and the image+text fusion.

Usage (from the project root):
    python app.py                       # best model from artifacts/results/best_run.json
    python app.py --share               # public link (e.g. from Colab)
    python app.py --run-dir artifacts/runs/resnet50_photo --model resnet50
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


@dataclass
class DemoResult:
    page: Image.Image                    # the corrected page the model saw
    image_probs: dict[str, float]        # all 8 classes
    cam: Image.Image | None              # Grad-CAM overlay (None for DiT)
    text_probs: dict | None              # OCR text model (None without text model or Tesseract)
    fused_probs: dict | None             # w * image + (1 - w) * text


def _as_dict(p: np.ndarray) -> dict[str, float]:
    return {c: float(v) for c, v in zip(CLASSES, p)}


def _tesseract_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


class Predictor:
    """Loads the image model (and optionally the text model) once; `predict` handles one upload."""

    def __init__(self, run_dir: Path, model_name: str, variant: str = "warp", text_model_path: Path | None = None,
                 fusion_w: float = 0.5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name, self.variant, self.fusion_w = model_name, variant, fusion_w
        self.model = load_best(build_model(model_name, pretrained=False), run_dir).to(self.device).eval()
        self.transform = build_transform("none", train=False, norm=MODEL_NORM[model_name])

        # The text model is optional: it needs the file from notebook 06 *and* a Tesseract installation.
        self.text_model = None
        if text_model_path is not None and Path(text_model_path).exists():
            if _tesseract_available():
                from docclf.text_model import TextClassifier   # created in the last project step
                self.text_model = TextClassifier.load(text_model_path)
            else:
                print("Tesseract not found: text model disabled")

    @property
    def has_text(self) -> bool:
        return self.text_model is not None

    def predict(self, img) -> DemoResult:
        """`img` is a file path (EXIF rotation applied) or a PIL image."""
        if isinstance(img, (str, Path)):
            photo = load_image(Path(img))
        else:
            photo = ImageOps.exif_transpose(img).convert("L")

        page = prepare_photo(photo, self.variant)          # corrected page at the training-page scale
        x = self.transform(page).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p_img = torch.softmax(self.model(x).float(), dim=1)[0].cpu().numpy()

        cam = None
        if self.model_name != "dit_base":
            cam = gradcam_overlay(self.model, self.model_name, x, page, int(p_img.argmax()))

        text_probs = fused_probs = None
        if self.has_text:
            from docclf.text_model import fuse, ocr_image, prepare_for_ocr
            # OCR wants resolution: the corrected page at full size (capped like notebook 06), not the 512-px input.
            text = ocr_image(prepare_for_ocr(preprocess_photo(photo, "warp")))
            p_txt = self.text_model.predict_proba([text])[0]
            text_probs, fused_probs = _as_dict(p_txt), _as_dict(fuse(p_img, p_txt, self.fusion_w))
        return DemoResult(page, _as_dict(p_img), cam, text_probs, fused_probs)


def build_ui(predictor: Predictor):
    """The Gradio page: one upload, the corrected page, the labels and the heat map."""
    import gradio as gr

    with gr.Blocks(title="Business document classifier") as demo:
        gr.Markdown("## Business document classifier\nUpload a photo or scan of an invoice, receipt, utility bill, "
                    "bank statement, quote, credit note, delivery note or certificate.")
        with gr.Row():
            upload = gr.Image(type="filepath", label="Document photo")
            page = gr.Image(type="pil", label="Corrected page (what the model sees)")
        with gr.Row():
            image_label = gr.Label(num_top_classes=3, label=f"Image model ({predictor.model_name})")
            cam = gr.Image(type="pil", label="Grad-CAM: where the model looked",
                           visible=predictor.model_name != "dit_base")
        with gr.Row(visible=predictor.has_text):
            text_label = gr.Label(num_top_classes=3, label="Text model (OCR)")
            fused_label = gr.Label(num_top_classes=3, label=f"Fusion (image weight {predictor.fusion_w:.1f})")

        def run(path):
            if path is None:
                return None, None, None, None, None
            r = predictor.predict(path)
            return r.page, r.image_probs, r.cam, r.text_probs, r.fused_probs

        upload.change(run, inputs=upload, outputs=[page, image_label, cam, text_label, fused_label])
    return demo


def main() -> None:
    art = artifacts_dir()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="training run folder with best.pt (default: best run)")
    parser.add_argument("--model", help="model name of that run (default: from best_run.json)")
    parser.add_argument("--text-model", type=Path, default=art / "text" / "text_model.joblib")
    parser.add_argument("--variant", default="warp", help="preprocessing variant: none, warp, warp_binarize")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()

    if args.run_dir is None or args.model is None:
        best = json.loads((art / "results" / "best_run.json").read_text())
        args.run_dir = args.run_dir or art / "runs" / best["run"]
        args.model = args.model or best["model"]
    fusion_path = art / "results" / "fusion.json"
    fusion_w = json.loads(fusion_path.read_text())["w"] if fusion_path.exists() else 0.5

    predictor = Predictor(args.run_dir, args.model, args.variant, args.text_model, fusion_w)
    print(f"model: {args.model} from {args.run_dir} | text model: {'on' if predictor.has_text else 'off'}")
    build_ui(predictor).launch(share=args.share)


if __name__ == "__main__":
    main()
