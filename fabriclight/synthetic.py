"""SYNTHETIC scenes with known reflectance and illumination."""
from dataclasses import dataclass

import numpy as np

from .core import encode


@dataclass
class Scene:
    reflectance: np.ndarray   # ground truth r, linear 0..1
    illumination: np.ndarray  # ground truth i
    photo: np.ndarray         # 8-bit sRGB BGR "product photo" of r * i
    reference: np.ndarray     # 8-bit sRGB BGR "gray card photo" under the same i
    gray: np.ndarray          # 8-bit grayscale of the photo


def make_scene(size: int = 384, falloff: float = 0.7, noise: float = 0.003,
               seed: int = 7) -> Scene:
    """A woven fabric lit by an off-centre lamp. `falloff` is 0 (even) to 0.9."""
    if not 0 <= falloff <= 0.9:
        raise ValueError("falloff must be between 0 and 0.9.")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    weave = np.sin(2 * np.pi * x / 8) * np.sin(2 * np.pi * y / 8)
    stripes = np.where((x // 48) % 2 == 0, 0.07, -0.07)
    r = np.clip(0.40 + 0.10 * weave + stripes, 0.05, 0.9).astype(np.float32)

    distance = ((x - 0.3 * size) ** 2 + (y - 0.35 * size) ** 2) / (0.9 * size) ** 2
    i = (1 - falloff * np.clip(distance, 0, 1)).astype(np.float32)

    def capture(lin):
        return np.dstack([encode(lin + rng.normal(0, noise, lin.shape))] * 3)

    photo = capture(r * i)
    return Scene(r, i, photo, capture(0.5 * i), photo[..., 0].copy())
