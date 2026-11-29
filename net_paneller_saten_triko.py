import os
import cv2
import numpy as np


def quantize_image(gray_img: np.ndarray, bits: int) -> np.ndarray:
    levels = 2 ** bits
    step = 256.0 / levels
    q = np.floor(gray_img.astype(np.float32) / step)
    if levels == 2:
        scaled = q * 255.0
    else:
        scaled = np.round(q * (255.0 / (levels - 1)))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def downsample_upsample(gray_img: np.ndarray, scale_factor: int) -> np.ndarray:
    h, w = gray_img.shape[:2]
    small_w = max(1, w // scale_factor)
    small_h = max(1, h // scale_factor)
    small = cv2.resize(gray_img, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def center_zoom_crop(gray_img: np.ndarray, zoom_ratio: float = 0.35) -> np.ndarray:
    """Merkezden belirgin bir detay bölgesi kesip büyütür."""
    h, w = gray_img.shape[:2]
    ch = max(32, int(h * zoom_ratio))
    cw = max(32, int(w * zoom_ratio))
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    crop = gray_img[y1:y1 + ch, x1:x1 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)


def make_panel(images: list[np.ndarray], target_h: int = 420) -> np.ndarray:
    resized = []
    for img in images:
        h, w = img.shape[:2]
        new_w = max(1, int(w * (target_h / h)))
        resized.append(cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA))
    return cv2.hconcat(resized)


def process_fabric(fabric_dir: str, gray_filename: str, prefix: str) -> None:
    gray_path = os.path.join(fabric_dir, gray_filename)
    gray = cv2.imread(gray_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print(f"Atlandı (bulunamadı): {gray_path}")
        return

    out_dir = os.path.join(fabric_dir, "net_paneller")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Tam kare ve zoom detay üzerinden daha sert sampling (1/4, 1/16, 1/32, 1/64)
    samp_full = [gray]
    samp_zoom = [center_zoom_crop(gray, 0.35)]
    for factor in [4, 16, 32, 64]:
        s = downsample_upsample(gray, factor)
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_sampling_1_of_{factor}.png"), s)
        samp_full.append(s)
        samp_zoom.append(center_zoom_crop(s, 0.35))

    cv2.imwrite(os.path.join(out_dir, f"{prefix}_panel_sampling_tam.png"), make_panel(samp_full))
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_panel_sampling_zoom.png"), make_panel(samp_zoom))

    # 2. Tam kare ve zoom detay üzerinden daha belirgin quantization (4, 3, 2, 1 bit)
    quant_full = [gray]
    quant_zoom = [center_zoom_crop(gray, 0.35)]
    for bits in [4, 3, 2, 1]:
        q = quantize_image(gray, bits)
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_quantization_{bits}bit.png"), q)
        quant_full.append(q)
        quant_zoom.append(center_zoom_crop(q, 0.35))

    cv2.imwrite(os.path.join(out_dir, f"{prefix}_panel_quantization_tam.png"), make_panel(quant_full))
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_panel_quantization_zoom.png"), make_panel(quant_zoom))

    print(f"Net paneller oluşturuldu: {out_dir}")


def main():
    process_fabric("cikti_saten", "01_saten_gray.png", "saten")

    triko_dir = "cikti_kumas2" if os.path.exists(os.path.join("cikti_kumas2", "01_kumas2_gray.png")) else "cikti_triko"
    triko_gray = "01_kumas2_gray.png" if os.path.exists(os.path.join(triko_dir, "01_kumas2_gray.png")) else "01_triko_gray.png"
    process_fabric(triko_dir, triko_gray, "triko")


if __name__ == "__main__":
    main()
