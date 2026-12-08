"""Redact personal data from document photos and copy them into the Cambodian dataset.

For every image in SOURCE_DIR a window opens. Drag boxes over personal data (names, account numbers,
addresses, barcodes, QR codes...); each box is filled solid black. Press Enter to save. The saved copy is:
- turned upright (the phone's EXIF rotation applied),
- stripped of all metadata, including GPS location,
- given a unique name: <prefix>_001.jpg, <prefix>_002.jpg, ...

With --label, a draft row for each saved photo is appended to labels.csv; source, printed_title and
ambiguous are left for a person to fill in. With --labels-from, the row for each saved photo is copied from a
per-photo draft (data/cambodia/labels_draft.csv, keyed by the original's path) instead, and the window title
shows that draft's "redact" hint: what personal data to black out. Progress is recorded in redaction_log.csv next to the
destination folder, so you can quit at any time and continue later: images already handled are not asked
again.

Keys in the window:
    drag mouse     draw a black box
    u              undo the last box
    r              rotate the photo 90 degrees (for sideways photos; clears boxes)
    Enter / Space  save this image (with or without boxes) and go to the next
    s              skip this image (not copied; it will not be asked again)
    q / Esc        quit (everything saved so far is kept)

Usage (from the project root):
    python tools/redact.py document_dataset/electricity_bill data/cambodia/images --prefix elec \
        --label utility_bill --subtype electricity --source EDC
    python tools/redact.py document_dataset/receipts data/cambodia/images --prefix rec --label receipt
    python tools/redact.py document_dataset/invoice data/cambodia/images --prefix inv \
        --labels-from data/cambodia/labels_draft.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LABELS = ["invoice", "receipt", "utility_bill", "bank_statement", "quote", "credit_note", "delivery_note",
          "certificate", "other"]
LABEL_COLUMNS = ["filename", "label", "subtype", "source", "printed_title", "ambiguous", "notes"]
LOG_COLUMNS = ["original", "saved", "boxes"]

WINDOW = "redact"
MAX_W, MAX_H = 1100, 820          # the photo is shown scaled to fit this; boxes are mapped back to full size


# ---------------------------------------------------------------------------------------------------------------
# Image handling (no GUI)
# ---------------------------------------------------------------------------------------------------------------

def load_upright(path: Path) -> Image.Image:
    """Open an image upright (EXIF rotation applied) as RGB; transparent areas become white."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            white = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(white, im)
        return im.convert("RGB")


def apply_boxes(img: Image.Image, boxes: list[tuple[int, int, int, int]]) -> Image.Image:
    """Fill each (x0, y0, x1, y1) box, in full-resolution pixels, with solid black."""
    a = np.asarray(img).copy()
    for x0, y0, x1, y1 in boxes:
        a[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
    return Image.fromarray(a)


def save_clean(img: Image.Image, path: Path) -> None:
    """Save as JPEG without any metadata: no EXIF, so no GPS location, camera or date."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = Image.new("RGB", img.size)
    clean.paste(img)                       # a fresh image carries no metadata from the original
    clean.save(path, format="JPEG", quality=95)


def next_number(dest: Path, prefix: str) -> int:
    """1 + the highest number already used for <prefix>_NNN.jpg in `dest`."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.jpg$", re.IGNORECASE)
    used = [int(m.group(1)) for p in dest.glob("*.jpg") if (m := pattern.match(p.name))] if dest.exists() else []
    return max(used, default=0) + 1


def read_draft(draft_path: Path, root: Path) -> dict[str, dict]:
    """Per-photo draft labels, keyed by the resolved path of `original` (written relative to `root`)."""
    with open(draft_path, encoding="utf-8-sig", newline="") as f:
        return {str((root / row["original"]).resolve()): row for row in csv.DictReader(f)}


def read_log(log_path: Path) -> set[str]:
    """Originals already handled (saved or skipped) in earlier sessions."""
    if not log_path.exists():
        return set()
    with open(log_path, encoding="utf-8", newline="") as f:
        return {row["original"] for row in csv.DictReader(f)}


def append_row(path: Path, columns: list[str], row: dict, bom: bool = False) -> None:
    """Append one CSV row, writing the header first if the file is new (with a UTF-8 byte-order mark if `bom`,
    which makes Excel show Khmer text correctly)."""
    new = not path.exists()
    with open(path, "a", encoding="utf-8-sig" if new and bom else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------------------------------------------
# The interactive window
# ---------------------------------------------------------------------------------------------------------------

def ask_boxes(img: Image.Image, title: str) -> tuple[str, list[tuple[int, int, int, int]], Image.Image]:
    """Show `img` and let the user draw boxes.

    Returns (action, boxes in full-resolution pixels, possibly rotated image), action in {"save", "skip", "quit"}.
    """
    state = {"img": img, "boxes": [], "start": None, "current": None}

    def scale() -> float:
        w, h = state["img"].size
        return min(1.0, MAX_W / w, MAX_H / h)

    def display() -> np.ndarray:
        s = scale()
        w, h = state["img"].size
        view = cv2.cvtColor(np.asarray(state["img"].resize((round(w * s), round(h * s)))), cv2.COLOR_RGB2BGR)
        for x0, y0, x1, y1 in state["boxes"]:
            cv2.rectangle(view, (round(x0 * s), round(y0 * s)), (round(x1 * s), round(y1 * s)), (0, 0, 0), -1)
        if state["start"] and state["current"]:
            cv2.rectangle(view, state["start"], state["current"], (0, 0, 255), 2)
        bar = np.full((44, view.shape[1], 3), 245, np.uint8)
        cv2.putText(bar, f"{title}  |  boxes: {len(state['boxes'])}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1)
        cv2.putText(bar, "drag=box  u=undo  r=rotate  Enter=save  s=skip  q=quit", (8, 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
        return np.vstack([view, bar])

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"], state["current"] = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["start"]:
            state["current"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["start"]:
            (xa, ya), s = state["start"], scale()
            x0, x1 = sorted((xa, x))
            y0, y1 = sorted((ya, y))
            if x1 - x0 > 2 and y1 - y0 > 2:           # ignore accidental clicks
                state["boxes"].append((int(x0 / s), int(y0 / s), int(np.ceil(x1 / s)), int(np.ceil(y1 / s))))
            state["start"] = state["current"] = None

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        cv2.imshow(WINDOW, display())
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:     # window closed with the X button
            return "quit", [], state["img"]
        if key in (13, 32):
            return "save", state["boxes"], state["img"]
        if key == ord("s"):
            return "skip", [], state["img"]
        if key in (ord("q"), 27):
            return "quit", [], state["img"]
        if key == ord("u") and state["boxes"]:
            state["boxes"].pop()
        if key == ord("r"):
            state["img"], state["boxes"] = state["img"].rotate(-90, expand=True), []


# ---------------------------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------------------------

def run(source: Path, dest: Path, prefix: str, label: str | None, subtype: str, src_name: str, ask=ask_boxes,
        draft: dict[str, dict] | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)          # also creates the folder for the log and labels.csv
    log_path = dest.parent / "redaction_log.csv"
    labels_path = dest.parent / "labels.csv"
    done = read_log(log_path)
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    todo = [p for p in images if str(p.resolve()) not in done]
    others = [p.name for p in source.iterdir() if p.is_file() and p.suffix.lower() not in IMAGE_EXTENSIONS
              and p.name.lower() != "desktop.ini"]
    if others:
        print("not images (ignored; HEIC must be exported as JPG first):", others)
    print(f"{len(images)} images in {source}, {len(images) - len(todo)} already handled, {len(todo)} to do")

    n = next_number(dest, prefix)
    for i, path in enumerate(todo, start=1):
        row = draft.get(str(path.resolve())) if draft is not None else None
        if draft is not None and row is None:
            print(f"{path.name}: not in the draft labels; it will be saved without a labels.csv row")
        hint = f"  |  redact: {row['redact']}" if row and row.get("redact") else ""
        action, boxes, img = ask(load_upright(path), f"{i}/{len(todo)}  {path.name}{hint}")
        if action == "quit":
            print("stopped; run the same command again to continue")
            break
        saved = ""
        if action == "save":
            saved = f"{prefix}_{n:03d}.jpg"
            save_clean(apply_boxes(img, boxes), dest / saved)
            n += 1
            origin = f"from {path.parent.name}/{path.name}"
            if row:
                notes = f"{row['notes']}; {origin}" if row.get("notes") else origin
                append_row(labels_path, LABEL_COLUMNS, {
                    **{c: row.get(c, "") for c in LABEL_COLUMNS}, "filename": saved, "notes": notes}, bom=True)
            elif label:
                append_row(labels_path, LABEL_COLUMNS, {
                    "filename": saved, "label": label, "subtype": subtype, "source": src_name,
                    "printed_title": "", "ambiguous": "", "notes": origin},
                    bom=True)
        append_row(log_path, LOG_COLUMNS, {"original": str(path.resolve()), "saved": saved, "boxes": len(boxes)})
        print(f"{path.name}: " + (f"saved as {saved} with {len(boxes)} box(es)" if saved else "skipped"))
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="folder with the original photos")
    ap.add_argument("dest", type=Path, help="where redacted copies go (normally data/cambodia/images)")
    ap.add_argument("--prefix", required=True, help="file-name prefix for the copies, e.g. inv, rec, elec")
    ap.add_argument("--label", choices=LABELS, help="also append a draft labels.csv row with this label")
    ap.add_argument("--subtype", default="", choices=["", "electricity", "water"], help="utility bills only")
    ap.add_argument("--source", dest="src_name", default="", help="issuer, if the whole folder has one (e.g. EDC)")
    ap.add_argument("--labels-from", type=Path, help="per-photo draft labels (e.g. data/cambodia/labels_draft.csv); "
                    "its row for each saved photo goes to labels.csv")
    args = ap.parse_args()
    if not args.source.is_dir():
        sys.exit(f"not a folder: {args.source}")
    if args.subtype and args.label != "utility_bill":
        sys.exit("--subtype is only for --label utility_bill")
    if args.labels_from and (args.label or args.subtype or args.src_name):
        sys.exit("--labels-from replaces --label/--subtype/--source; give one or the other")
    draft = read_draft(args.labels_from, Path(__file__).resolve().parents[1]) if args.labels_from else None
    run(args.source, args.dest, args.prefix, args.label, args.subtype, args.src_name, draft=draft)


if __name__ == "__main__":
    main()
