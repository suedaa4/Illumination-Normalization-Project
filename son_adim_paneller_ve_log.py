import os
import cv2
import numpy as np


def make_side_by_side(images: list[np.ndarray], target_h: int = 400) -> np.ndarray:
    resized = []
    for img in images:
        h, w = img.shape[:2]
        new_w = max(1, int(w * (target_h / h)))
        resized.append(cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA))
    return cv2.hconcat(resized)


def build_panels_for_fabric(fabric_dir: str, base_gray_name: str, out_subdir: str) -> None:
    base_path = os.path.join(fabric_dir, base_gray_name)
    base_gray = cv2.imread(base_path, cv2.IMREAD_GRAYSCALE)
    if base_gray is None:
        print(f"Atlandı (bulunamadı): {base_path}")
        return

    panel_dir = os.path.join(fabric_dir, out_subdir)
    os.makedirs(panel_dir, exist_ok=True)

    sampling_files = [
        "02_sampling_1_of_2.png",
        "02_sampling_1_of_4.png",
        "02_sampling_1_of_8.png",
        "02_sampling_1_of_16.png",
    ]
    sampling_imgs = [base_gray]
    for fn in sampling_files:
        p = os.path.join(fabric_dir, fn)
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is not None:
            sampling_imgs.append(im)
    if len(sampling_imgs) > 1:
        cv2.imwrite(
            os.path.join(panel_dir, "panel_sampling.png"),
            make_side_by_side(sampling_imgs),
        )

    quant_files = [
        "03_quantization_5bit.png",
        "03_quantization_4bit.png",
        "03_quantization_3bit.png",
        "03_quantization_2bit.png",
    ]
    quant_imgs = [base_gray]
    for fn in quant_files:
        p = os.path.join(fabric_dir, fn)
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is not None:
            quant_imgs.append(im)
    if len(quant_imgs) > 1:
        cv2.imwrite(
            os.path.join(panel_dir, "panel_quantization.png"),
            make_side_by_side(quant_imgs),
        )

    print(f"Paneller oluşturuldu: {panel_dir}")


def save_log_difference_image(saten_dir: str) -> None:
    norm_dir = os.path.join(saten_dir, "normalizasyon_ve_paneller")
    f_path = os.path.join(saten_dir, "01_saten_gray.png")
    i_path = os.path.join(norm_dir, "04_illumination_i.png")

    f_gray = cv2.imread(f_path, cv2.IMREAD_GRAYSCALE)
    i_gray = cv2.imread(i_path, cv2.IMREAD_GRAYSCALE)
    if f_gray is None or i_gray is None:
        print("Log farkı atlandı: saten veya aydınlatma görüntüsü eksik.")
        return

    f = np.maximum(f_gray.astype(np.float32), 1.0)
    i = np.maximum(cv2.GaussianBlur(i_gray.astype(np.float32), (15, 15), 0), 1.0)

    ln_r = np.log(f) - np.log(i)
    ln_r_vis = cv2.normalize(ln_r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    out_file = os.path.join(norm_dir, "07_log_difference_ln_r.png")
    cv2.imwrite(out_file, ln_r_vis)
    print(f"Log fark görüntüsü kaydedildi: {out_file}")


def main():
    saten_dir = "cikti_saten"
    triko_dir = "cikti_kumas2"

    build_panels_for_fabric(saten_dir, "01_saten_gray.png", "normalizasyon_ve_paneller")
    build_panels_for_fabric(triko_dir, "01_kumas2_gray.png", "paneller")
    save_log_difference_image(saten_dir)


if __name__ == "__main__":
    main()
