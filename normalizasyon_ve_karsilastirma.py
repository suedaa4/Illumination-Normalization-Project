import os
import cv2
import numpy as np


def normalize_division(f_gray: np.ndarray, i_gray: np.ndarray) -> np.ndarray:
  """r(x,y) = f(x,y) / i(x,y) normalizasyonu ve 0-255 görsel çıktısı."""
  f = f_gray.astype(np.float32)
  i = i_gray.astype(np.float32)
  i_smooth = cv2.GaussianBlur(i, (15, 15), 0)
  eps = 1e-5
  r = f / (i_smooth + eps)
  r_norm = cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX)
  return r_norm.astype(np.uint8)


def normalize_log_domain(f_gray: np.ndarray, i_gray: np.ndarray) -> np.ndarray:
  """ln r = ln f - ln i dönüşümü ve 0-255 görsel çıktısı."""
  f = np.maximum(f_gray.astype(np.float32), 1.0)
  i = np.maximum(
      cv2.GaussianBlur(i_gray.astype(np.float32), (15, 15), 0), 1.0
  )
  ln_r = np.log(f) - np.log(i)
  r_from_log = np.exp(ln_r)
  r_norm = cv2.normalize(r_from_log, None, 0, 255, cv2.NORM_MINMAX)
  return r_norm.astype(np.uint8)


def make_side_by_side(images: list[np.ndarray], target_h: int = 400) -> np.ndarray:
  """Farklı genişlikteki gri görüntüleri aynı yüksekliğe getirip yan yana birleştirir."""
  resized = []
  for img in images:
    h, w = img.shape[:2]
    new_w = max(1, int(w * (target_h / h)))
    resized.append(cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA))
  return cv2.hconcat(resized)


def main():
  in_dir = "cikti_saten"
  out_dir = os.path.join(in_dir, "normalizasyon_ve_paneller")
  os.makedirs(out_dir, exist_ok=True)

  f_path = os.path.join(in_dir, "01_saten_gray.png")
  f_gray = cv2.imread(f_path, cv2.IMREAD_GRAYSCALE)
  if f_gray is None:
    raise FileNotFoundError(f"Önce saten_analiz.py ile şu dosyayı üret: {f_path}")

  # 1. Sampling yan yana paneli
  sampling_files = [
      "02_sampling_1_of_2.png",
      "02_sampling_1_of_4.png",
      "02_sampling_1_of_8.png",
      "02_sampling_1_of_16.png",
  ]
  sampling_imgs = [f_gray]
  for fn in sampling_files:
    p = os.path.join(in_dir, fn)
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is not None:
      sampling_imgs.append(im)
  if len(sampling_imgs) > 1:
    cv2.imwrite(
        os.path.join(out_dir, "panel_sampling.png"), make_side_by_side(sampling_imgs)
    )

  # 2. Quantization yan yana paneli
  quant_files = [
      "03_quantization_5bit.png",
      "03_quantization_4bit.png",
      "03_quantization_3bit.png",
      "03_quantization_2bit.png",
  ]
  quant_imgs = [f_gray]
  for fn in quant_files:
    p = os.path.join(in_dir, fn)
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is not None:
      quant_imgs.append(im)
  if len(quant_imgs) > 1:
    cv2.imwrite(
        os.path.join(out_dir, "panel_quantization.png"), make_side_by_side(quant_imgs)
    )

  # 3. Referans kartı ile r = f/i ve log domain normalizasyonu
  ref_path = r"C:\Users\EXCALIBUR\OneDrive\Masaüstü\Resimler\Film Rulosu\Ekran görüntüsü 2026-11-27 153221.png"
  ref_bgr = cv2.imread(ref_path)
  if ref_bgr is None:
    raise FileNotFoundError(f"Referans görseli okunamadı: {ref_path}")

  ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
  h, w = ref_gray.shape[:2]
  ref_cropped = ref_gray[0 : int(h * 0.86), 0 : int(w * 0.82)]
  ref_resized = cv2.resize(
      ref_cropped, (f_gray.shape[1], f_gray.shape[0]), interpolation=cv2.INTER_AREA
  )

  r_div = normalize_division(f_gray, ref_resized)
  r_log = normalize_log_domain(f_gray, ref_resized)

  cv2.imwrite(os.path.join(out_dir, "04_illumination_i.png"), ref_resized)
  cv2.imwrite(os.path.join(out_dir, "05_reflectance_div.png"), r_div)
  cv2.imwrite(os.path.join(out_dir, "06_reflectance_log.png"), r_log)
  cv2.imwrite(
      os.path.join(out_dir, "panel_normalizasyon.png"),
      make_side_by_side([f_gray, ref_resized, r_div, r_log]),
  )
  print(f"Normalizasyon ve paneller tamamlandı: {out_dir}")


if __name__ == "__main__":
  main()