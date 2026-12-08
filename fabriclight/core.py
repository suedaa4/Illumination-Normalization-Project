"""Image processing core. Model: f(x,y) = i(x,y) * r(x,y).

Images arrive as 8-bit BGR (OpenCV order). The model describes light intensity,
but JPEG/PNG values are gamma encoded, so all arithmetic is done after sRGB
decoding to linear light. This is an approximation: phone cameras also apply
their own tone mapping, which cannot be undone from the file.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# Smallest value allowed in a denominator or logarithm (linear light, 0..1).
EPS = 1e-4
# Illumination is never treated as darker than this share of its mean (gain <= 20x).
MIN_ILLUMINATION_SHARE = 0.05
MAX_PIXELS = 40_000_000
# Linear-light luminance weights (Rec. 709), in BGR order.
LUMA = np.array([0.0722, 0.7152, 0.2126], np.float32)


def decode_image(data: bytes) -> np.ndarray:
    """Decode an uploaded file into an 8-bit BGR image, or raise ValueError."""
    if not data:
        raise ValueError("The file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The file is not a readable JPG or PNG image.")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise ValueError("The image is larger than 40 megapixels. Resize it first.")
    return img


def linearize(img: np.ndarray) -> np.ndarray:
    """8-bit sRGB values -> linear light in 0..1."""
    v = img.astype(np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def encode(lin: np.ndarray) -> np.ndarray:
    """Linear light -> 8-bit sRGB. Values outside 0..1 are clipped."""
    v = np.clip(lin, 0.0, 1.0)
    v = np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.round(v * 255.0).astype(np.uint8)


def luminance(bgr: np.ndarray) -> np.ndarray:
    """Linear-light grayscale image of an 8-bit BGR (or grayscale) image."""
    lin = linearize(bgr)
    return lin if lin.ndim == 2 else (lin @ LUMA).astype(np.float32)


def _check(f: np.ndarray, i: np.ndarray) -> None:
    if f.size == 0 or f.shape != i.shape:
        raise ValueError("Image and illumination must be non-empty and the same size.")
    for a in (f, i):
        if not np.isfinite(a).all() or a.min() < 0:
            raise ValueError("Intensities must be finite and non-negative.")


def divide(f: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Direct division: r = f / i."""
    _check(f, i)
    return f / np.maximum(i, EPS)


def log_normalize(f: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log domain: ln r = ln f - ln i, then r = exp(ln r). Returns (r, ln r)."""
    _check(f, i)
    ln_r = np.log(np.maximum(f, EPS)) - np.log(np.maximum(i, EPS))
    return np.exp(ln_r), ln_r


def estimate_illumination(bgr: np.ndarray, sigma_share: float = 0.08) -> np.ndarray:
    """APPROXIMATION for photos without a reference card.

    Assumes illumination varies slowly and fabric detail varies quickly:
    i = exp(Gaussian(ln f)). `sigma_share` is the Gaussian sigma as a share of the
    longer image side. Large printed patterns are wrongly treated as lighting,
    and sharp shadow edges are only partly removed.
    """
    if not 0 < sigma_share <= 1:
        raise ValueError("sigma_share must be in (0, 1].")
    log_f = np.log(np.maximum(luminance(bgr), EPS))
    h, w = log_f.shape
    # A very wide blur has no fine detail, so compute it on a small copy.
    scale = min(1.0, 256 / max(h, w))
    small = cv2.resize(log_f, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    sigma = max(sigma_share * max(small.shape), 0.5)
    blurred = cv2.GaussianBlur(small, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return np.exp(cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR))


def reference_illumination(ref_bgr: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, list[str]]:
    """Illumination from a full-frame photo of a flat gray card. Returns (i, warnings).

    A gray card reflects equally everywhere, so its brightness is c * i(x,y) for
    an unknown constant c. The constant cancels in `normalize`.
    """
    h, w = shape
    rh, rw = ref_bgr.shape[:2]
    if abs((rw / rh) / (w / h) - 1) > 0.02:
        raise ValueError(
            f"Reference ({rw}x{rh}) and product photo ({w}x{h}) have different aspect "
            "ratios. Shoot both from the same camera position without cropping."
        )
    gray = luminance(ref_bgr)
    warnings = []
    if gray.std() / max(float(gray.mean()), EPS) < 0.005:
        warnings.append(
            "The reference is almost perfectly uniform, so the correction will change "
            "nothing. Make sure it is a real photo of the card, not a flat colour image."
        )
    if (np.asarray(ref_bgr) >= 254).mean() > 0.01:
        warnings.append("The reference has clipped highlights. Lower the exposure and reshoot.")
    if gray.mean() < 0.03:
        warnings.append("The reference is very dark, so noise will be amplified.")
    gray = cv2.GaussianBlur(gray, (0, 0), 3)  # suppress sensor noise and card grain
    return cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR), warnings


@dataclass
class Result:
    linear_in: np.ndarray     # f, linear grayscale
    illumination: np.ndarray  # i, linear
    reflectance: np.ndarray   # r = f / i (relative, not clipped)
    level: float              # mean illumination used to restore exposure
    gray_in: np.ndarray       # 8-bit sRGB
    gray_out: np.ndarray      # 8-bit sRGB
    color_out: np.ndarray     # 8-bit sRGB BGR
    clipped_share: float      # share of output pixels brighter than white


def normalize(bgr: np.ndarray, illumination: np.ndarray, method: str = "division") -> Result:
    """Remove illumination from a photo.

    The output is r * mean(i) ("flat-field correction"): the surface as it would
    look under even light of average strength. No per-image contrast stretch is
    applied, so tones stay comparable between photos.
    """
    if method not in ("division", "log"):
        raise ValueError("method must be 'division' or 'log'.")
    f = luminance(bgr)
    _check(f, illumination)
    level = max(float(illumination.mean()), EPS)
    i = np.maximum(illumination, level * MIN_ILLUMINATION_SHARE)
    r = divide(f, i) if method == "division" else log_normalize(f, i)[0]
    flat = r * level

    # Colour: apply one gain to all three channels so their ratios are unchanged.
    lin = linearize(bgr)
    if lin.ndim == 2:
        lin = np.dstack([lin] * 3)
    color = lin * (level / i)[..., None]
    color /= np.maximum(color.max(axis=2, keepdims=True), 1.0)  # clip without hue shift

    return Result(f, illumination, r, level, encode(f), encode(flat), encode(color),
                  float((flat > 1).mean()))


def sample(gray: np.ndarray, factor: int) -> np.ndarray:
    """Spatial sampling: keep 1/factor of the resolution, then enlarge with no smoothing."""
    if factor < 1:
        raise ValueError("factor must be 1 or larger.")
    if factor == 1:
        return gray.copy()
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (max(1, w // factor), max(1, h // factor)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def quantize(gray: np.ndarray, bits: int) -> np.ndarray:
    """Uniform quantization to 2**bits gray levels, spread over 0..255."""
    if not 1 <= bits <= 8:
        raise ValueError("bits must be between 1 and 8.")
    levels = 2 ** bits
    index = gray.astype(np.uint16) * levels // 256
    return np.round(index * (255.0 / (levels - 1))).astype(np.uint8)
