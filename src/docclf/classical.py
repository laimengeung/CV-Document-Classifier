"""Classical baseline: ORB keypoints -> bag of visual words -> SVM (lecture 5: feature detection/description).

ORB = FAST corner keypoints + rotated BRIEF binary descriptors (256 bits, compared with the Hamming distance).
A page has a variable number of descriptors, so we turn it into a fixed-length vector:
1. learn a "visual vocabulary" of k typical descriptors with k-means on training descriptors;
2. describe each page by how often each visual word occurs (a normalised histogram);
3. classify histograms with a linear SVM.
No deep learning and no GPU: this shows what hand-crafted features achieve on layout alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CLASSES, SEED

_MAX_KMEANS_DESCRIPTORS = 200_000


def orb_descriptors(img: Image.Image, n_features: int = 500) -> np.ndarray:
    """ORB descriptors of a page: a (k, 32) uint8 array (32 bytes = 256 bits each); (0, 32) if no keypoints."""
    gray = np.asarray(img.convert("L"))
    _, desc = cv2.ORB_create(nfeatures=n_features).detectAndCompute(gray, None)
    if desc is None:          # blank or very faint page: no corners found
        return np.zeros((0, 32), dtype=np.uint8)
    return desc


def orb_keypoint_image(img: Image.Image, n_features: int = 500) -> np.ndarray:
    """RGB image of the page with its ORB keypoints drawn (circle size = scale, line = orientation)."""
    gray = np.asarray(img.convert("L"))
    kps = cv2.ORB_create(nfeatures=n_features).detect(gray, None)
    out = cv2.drawKeypoints(gray, kps, None, color=(0, 160, 255),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _unpack(desc: np.ndarray) -> np.ndarray:
    """Binary descriptors (k, 32) uint8 -> (k, 256) float32 of 0/1, so k-means can average them."""
    return np.unpackbits(desc, axis=1).astype(np.float32)


class BoVWClassifier:
    """ORB bag-of-visual-words + linear SVM, with the scikit-learn-like fit / predict_proba interface."""

    def __init__(self, k: int = 256, n_features: int = 500, seed: int = SEED):
        self.k, self.n_features, self.seed = k, n_features, seed
        self.kmeans: MiniBatchKMeans | None = None
        self.scaler: StandardScaler | None = None
        self.svm: SVC | None = None

    # -- features -------------------------------------------------------------------------------------------
    def _descriptors(self, images: Iterable[Image.Image]) -> list[np.ndarray]:
        """ORB descriptors of every image, computed in parallel threads (OpenCV releases the GIL)."""
        return Parallel(n_jobs=-1, prefer="threads")(
            delayed(orb_descriptors)(im, self.n_features) for im in images)

    def _histograms(self, descs: list[np.ndarray]) -> np.ndarray:
        """Visual-word histogram per page: L1-normalised, then square-rooted (Hellinger kernel trick).

        The square root damps very frequent words (e.g. text-corner keypoints) so rarer layout words count too.
        A page without keypoints gets an all-zero histogram.
        """
        H = np.zeros((len(descs), self.k), dtype=np.float32)
        for i, d in enumerate(descs):
            if len(d):
                words = self.kmeans.predict(_unpack(d))
                h = np.bincount(words, minlength=self.k).astype(np.float32)
                H[i] = np.sqrt(h / h.sum())
        return H

    # -- training / inference -------------------------------------------------------------------------------
    def fit(self, images: Iterable[Image.Image], labels: list[str]) -> "BoVWClassifier":
        descs = self._descriptors(images)

        # 1. vocabulary: k-means on (at most 200k) randomly sampled training descriptors
        all_desc = np.concatenate([d for d in descs if len(d)], axis=0)
        rng = np.random.default_rng(self.seed)
        if len(all_desc) > _MAX_KMEANS_DESCRIPTORS:
            all_desc = all_desc[rng.choice(len(all_desc), _MAX_KMEANS_DESCRIPTORS, replace=False)]
        self.kmeans = MiniBatchKMeans(n_clusters=self.k, random_state=self.seed, batch_size=4096, n_init=3)
        self.kmeans.fit(_unpack(all_desc))

        # 2. page histograms -> 3. standardised features -> linear SVM with probability outputs
        X = self._histograms(descs)
        self.scaler = StandardScaler().fit(X)
        self.svm = SVC(kernel="linear", C=1.0, probability=True, random_state=self.seed)
        self.svm.fit(self.scaler.transform(X), list(labels))
        return self

    def predict_proba(self, images: Iterable[Image.Image]) -> np.ndarray:
        """(N, 8) class probabilities, columns in CLASSES order (0 for classes not seen in fit)."""
        X = self.scaler.transform(self._histograms(self._descriptors(images)))
        p = self.svm.predict_proba(X)
        out = np.zeros((len(X), len(CLASSES)), dtype=np.float64)
        for j, c in enumerate(self.svm.classes_):
            out[:, CLASSES.index(c)] = p[:, j]
        return out

    # -- persistence ----------------------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "BoVWClassifier":
        return joblib.load(path)
