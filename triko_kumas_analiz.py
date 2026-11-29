import os
import cv2
import numpy as np


def quantize_image(gray_img: np.ndarray, bits: int) -> np.ndarray:
  """8-bit gri görüntüyü (0-255) verilen bit derinliğine niceleyip 0-255 aralığına ölçekler."""
  levels = 2**bits
  step = 256 / levels
  q = np.floor(gray_img.astype(np.float32) / step)
  scaled = np.round(q * (255.0 / (levels - 1)))
  return np.clip(scaled, 0, 255).astype(np.uint8)


def downsample_upsample(
    gray_img: np.ndarray, scale_factor: int
) -> np.ndarray:
  """Çözünürlüğü düşürüp kıyaslama için aynı boyuta geri getirir."""
  h, w = gray_img.shape[:2]
  small_w = max(1, w // scale_factor)
  small_h = max(1, h // scale_factor)
  small = cv2.resize(gray_img, (small_w, small_h), interpolation=cv2.INTER_AREA)
  return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def main():
  input_path = (
      r"C:\Users\EXCALIBUR\OneDrive\Masaüstü\Resimler\Film Rulosu\WhatsApp Image"
      r" 2026-11-27 at 15.42.04.jpeg"
  )
  out_dir = "cikti_kumas2"
  os.makedirs(out_dir, exist_ok=True)

  img_bgr = cv2.imread(input_path)
  if img_bgr is None:
    raise FileNotFoundError(f"Görüntü bulunamadı: {input_path}")

  # 1. Gri tonlamaya çevirme
  gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  cv2.imwrite(os.path.join(out_dir, "01_kumas2_gray.png"), gray)

  # 2. Sampling (Örnekleme) deneyleri
  for factor in [2, 4, 8, 16]:
    sampled = downsample_upsample(gray, factor)
    cv2.imwrite(
        os.path.join(out_dir, f"02_sampling_1_of_{factor}.png"), sampled
    )

  # 3. Quantization (Niceleme) deneyleri
  for bits in [5, 4, 3, 2]:
    quantized = quantize_image(gray, bits)
    cv2.imwrite(
        os.path.join(out_dir, f"03_quantization_{bits}bit.png"), quantized
    )

  print(f"İşlem tamamlandı. Çıktılar '{out_dir}' klasörüne kaydedildi.")


if __name__ == "__main__":
  main()