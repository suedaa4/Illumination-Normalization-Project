"""Evaluation metrics.

Full-reference metrics (RMSE, PSNR, SSIM) need a known correct answer: use them
only on synthetic scenes or against the un-degraded original (sampling and
quantization). For real photos there is no ground truth, so only descriptive
indicators are available.
"""
import cv2
import numpy as np


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    error = rmse(a, b)
    return float("inf") if error == 0 else float(20 * np.log10(peak / error))


def ssim(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """Mean structural similarity (Wang et al. 2004), 11x11 Gaussian window."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def fit_scale(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Multiply by the least-squares constant. f/i fixes reflectance only up to a scale."""
    e = estimate.astype(np.float64)
    return e * (float((e * truth).sum()) / max(float((e * e).sum()), 1e-12))


def nonuniformity(gray: np.ndarray, grid: int = 8) -> float:
    """Spread of local mean brightness (std / mean over a grid x grid), in percent.

    Descriptive only: fabric that really has darker areas also raises this value.
    """
    blocks = cv2.resize(gray.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    return float(100 * blocks.std() / max(float(blocks.mean()), 1e-6))


def texture_correlation(a: np.ndarray, b: np.ndarray, sigma: float = 3.0) -> float:
    """Correlation of the fine detail (image minus its blur) of two images, -1..1."""
    def detail(x):
        x = x.astype(np.float32)
        return (x - cv2.GaussianBlur(x, (0, 0), sigma)).ravel()
    da, db = detail(a), detail(b)
    if da.std() < 1e-6 or db.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(da, db)[0, 1])
