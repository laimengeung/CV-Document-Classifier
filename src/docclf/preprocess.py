"""Preprocessing chain for phone photos of documents, built from lecture 4-5 techniques.

    1. grayscale                                    (Ch4 image representation)
    2. median filter, then Gaussian blur            (Ch5 filtering: salt-and-pepper noise, then fine texture)
    3. Canny edges, then dilation                   (Ch5 edges + morphology: close gaps in the page outline)
    4. largest external contour -> 4 corners        (Ch5 contours / corners)
    5. homography warp to an upright rectangle      (Ch5 homography)
    6. CLAHE, then adaptive thresholding            (Ch4 histograms + binary images), only for "warp_binarize"

If no convincing page outline is found, the chain falls back to the uncorrected grayscale image rather than
cropping to the wrong region. Convincing means: a 4-corner contour covering >= 20 % of the photo whose surround
is clearly darker than its inside. That rules out a table border on a page that fills the whole frame.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .config import STORE_LONG_SIDE

PRE_VARIANTS = ("none", "warp", "warp_binarize")

_DETECT_LONG_SIDE = 1000     # page detection runs on a copy at most this large (faster, less noise)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    TL has the smallest x+y, BR the largest; TR has the smallest y-x, BL the largest.
    """
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    dtype=np.float32)


def _detect(gray: np.ndarray, min_area_frac: float = 0.2) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    """Run steps 2-4 on a grayscale array. Returns (quad at full resolution or None, intermediate images)."""
    h, w = gray.shape
    scale = min(1.0, _DETECT_LONG_SIDE / max(h, w))
    small = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1.0 else gray.copy()

    # Step 2: median removes isolated specks; Gaussian smooths paper texture so Canny sees only strong edges.
    denoised = cv2.GaussianBlur(cv2.medianBlur(small, 3), (5, 5), 0)
    # Step 3: edges, then dilation joins broken segments of the page border into one closed outline.
    edges = cv2.Canny(denoised, 50, 150)
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    steps = {"denoised": denoised, "edges": edges, "dilated": dilated}

    # Step 4: the largest external contour, simplified to a polygon with tolerance 2 % of its perimeter.
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, steps
    largest = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(largest, 0.02 * cv2.arcLength(largest, True), True)
    if len(approx) != 4:
        return None, steps
    if cv2.contourArea(approx) < min_area_frac * small.shape[0] * small.shape[1]:
        return None, steps          # too small: probably a table or a logo box, not the page
    if not _background_differs(small, approx):
        return None, steps          # paper continues outside the quad: it is a box *on* the page (e.g. a table)
    return _order_corners(approx / scale), steps


_MIN_BACKGROUND_CONTRAST = 25    # gray levels between paper (inside) and background (outside)
_MIN_OUTSIDE_FRAC = 0.03         # below this, the quad is essentially the whole frame: nothing to compare


def _background_differs(gray: np.ndarray, quad: np.ndarray) -> bool:
    """True if the region outside the quad looks like background rather than more paper.

    When the page fills the frame, the largest 4-corner contour is often the item table printed on it, and
    it easily covers more than 20 % of the photo. Inside and outside are then both white paper. A real page on a
    desk or table has a clearly darker surround, so we require its median to be darker than the inside's.
    """
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [quad.reshape(-1, 2).astype(np.int32)], 255)
    outside = gray[mask == 0]
    if outside.size < _MIN_OUTSIDE_FRAC * gray.size:
        return True
    return float(np.median(gray[mask > 0])) - float(np.median(outside)) >= _MIN_BACKGROUND_CONTRAST


def find_page_quad(gray: np.ndarray, min_area_frac: float = 0.2) -> np.ndarray | None:
    """Find the page outline in a grayscale photo.

    Returns a (4, 2) float32 array of corners ordered TL, TR, BR, BL in full-resolution pixel coordinates, or
    None when no 4-corner contour covers at least `min_area_frac` of the image.
    """
    quad, _ = _detect(gray, min_area_frac)
    return quad


def _warp(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Step 5: map the 4 corners to an upright rectangle (homography), at full resolution.

    Output width/height are the longer of each pair of opposite edges, so no detail is lost.
    """
    tl, tr, br, bl = quad
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(gray, H, (width, height), flags=cv2.INTER_LINEAR, borderValue=255)


def _clahe(gray: np.ndarray) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation: evens out lighting tile by tile (8x8 grid)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive Gaussian thresholding: each pixel is compared with its 31x31 neighbourhood mean minus 15."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)


def preprocess_photo(img: Image.Image, variant: str) -> Image.Image:
    """Apply one preprocessing variant to a photo and return a mode "L" image.

    - "none":          grayscale only
    - "warp":          grayscale + page detection + perspective correction (falls back to grayscale)
    - "warp_binarize": "warp" + CLAHE + adaptive threshold
    """
    if variant not in PRE_VARIANTS:
        raise ValueError(f"unknown preprocessing variant {variant!r}; expected one of {PRE_VARIANTS}")
    gray = np.asarray(img.convert("L"))
    if variant == "none":
        return Image.fromarray(gray, mode="L")
    quad = find_page_quad(gray)
    page = _warp(gray, quad) if quad is not None else gray
    if variant == "warp_binarize":
        page = _binarize(_clahe(page))
    return Image.fromarray(page, mode="L")


def prepare_photo(img: Image.Image, variant: str, long_side: int = STORE_LONG_SIDE) -> Image.Image:
    """Preprocess a photo, then resize it so its long side is `long_side` (the stored training-page size).

    Models were trained on pages with a 512-px long side; ORB features in particular depend on scale, so a
    4000-px phone photo is brought to the same scale before any model sees it.
    """
    page = preprocess_photo(img, variant)
    scale = long_side / max(page.size)
    return page.resize((max(1, round(page.width * scale)), max(1, round(page.height * scale))), Image.LANCZOS)


def preprocess_steps(img: Image.Image) -> dict[str, np.ndarray]:
    """Every intermediate image of the chain, in order, for the report figure.

    Keys: gray, denoised, edges, dilated, contour (RGB, detected quad drawn in green; red text if none),
    warped, clahe, binary. denoised/edges/dilated are at detection resolution (long side <= 1000).
    """
    gray = np.asarray(img.convert("L"))
    quad, inter = _detect(gray)
    contour = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    thickness = max(2, max(gray.shape) // 200)
    if quad is not None:
        cv2.polylines(contour, [quad.astype(np.int32)], True, (0, 200, 0), thickness)
        for x, y in quad:
            cv2.circle(contour, (int(x), int(y)), thickness * 3, (255, 0, 0), -1)
    else:
        cv2.putText(contour, "no page found", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2)
    warped = _warp(gray, quad) if quad is not None else gray
    clahe = _clahe(warped)
    return {"gray": gray, **inter, "contour": contour, "warped": warped, "clahe": clahe,
            "binary": _binarize(clahe)}
