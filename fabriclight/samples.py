"""Bundled demo photographs (the project's original captures)."""
from pathlib import Path

import numpy as np

from .core import decode_image

ROOT = Path(__file__).resolve().parent.parent
ORIGINALS = ROOT / "assets" / "originals"

# name -> (file, kept width share, kept height share). The satin crop removes the
# lace hem in the bottom-right corner, matching the original experiment script.
FABRICS = {
    "Blush satin": ("satin_original.jpeg", 0.82, 0.86),
    "Grey rib knit": ("knit_original.jpeg", 1.0, 1.0),
}


def load_fabric(name: str) -> np.ndarray:
    file, keep_w, keep_h = FABRICS[name]
    img = decode_image((ORIGINALS / file).read_bytes())
    h, w = img.shape[:2]
    return img[: int(h * keep_h), : int(w * keep_w)]
