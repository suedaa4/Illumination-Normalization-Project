import os
import cv2
import numpy as np
import streamlit as st


st.set_page_config(
    page_title="Illumination Normalization & Reklam Çekimi Denetimi",
    layout="wide",
)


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
    if scale_factor <= 1:
        return gray_img.copy()
    h, w = gray_img.shape[:2]
    small_w = max(1, w // scale_factor)
    small_h = max(1, h // scale_factor)
    small = cv2.resize(gray_img, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def normalize_illumination(f_gray: np.ndarray, i_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.maximum(f_gray.astype(np.float32), 1.0)
    i_resized = cv2.resize(i_gray, (f_gray.shape[1], f_gray.shape[0]), interpolation=cv2.INTER_AREA)
    i_smooth = np.maximum(cv2.GaussianBlur(i_resized.astype(np.float32), (15, 15), 0), 1.0)

    # r = f / i
    r_div = f / i_smooth
    r_div_vis = cv2.normalize(r_div, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # ln r = ln f - ln i
    ln_r = np.log(f) - np.log(i_smooth)
    ln_r_vis = cv2.normalize(ln_r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return r_div_vis, ln_r_vis


def center_zoom(gray_img: np.ndarray, ratio: float = 0.35) -> np.ndarray:
    h, w = gray_img.shape[:2]
    ch = max(32, int(h * ratio))
    cw = max(32, int(w * ratio))
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    crop = gray_img[y1:y1 + ch, x1:x1 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)


def load_default_fabric(choice: str) -> np.ndarray | None:
    if choice == "Pudra Saten (Hazır)":
        p = os.path.join("cikti_saten", "01_saten_gray.png")
    else:
        p = (
            os.path.join("cikti_kumas2", "01_kumas2_gray.png")
            if os.path.exists(os.path.join("cikti_kumas2", "01_kumas2_gray.png"))
            else os.path.join("cikti_triko", "01_triko_gray.png")
        )
    if os.path.exists(p):
        return cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return None


def load_reference_card(f_shape: tuple[int, int]) -> np.ndarray:
    ref_candidates = [
        os.path.join("cikti_saten", "normalizasyon_ve_paneller", "04_illumination_i.png"),
        "ref_kart.png",
    ]
    for p in ref_candidates:
        if os.path.exists(p):
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if im is not None:
                return cv2.resize(im, (f_shape[1], f_shape[0]), interpolation=cv2.INTER_AREA)
    # Yoksa düz gri referans oluştur
    return np.full(f_shape, 128, dtype=np.uint8)


st.title("Aydınlatma Normalizasyonu ve Reklam Çekimi Kalite Denetim Arayüzü")
st.caption(
    "Görüntü Oluşum Modeli: f(x,y) = i(x,y) × r(x,y)  |  r = f / i  |  ln r = ln f - ln i"
)

# Sol Kontrol Paneli
st.sidebar.header("1. Kumaş ve Çekim Seçimi")
source_mode = st.sidebar.radio("Görsel Kaynağı", ["Proje Kumaşları", "Yeni Görsel Yükle"])

f_gray = None
if source_mode == "Proje Kumaşları":
    fabric_choice = st.sidebar.selectbox("Kumaş Türü", ["Pudra Saten (Hazır)", "Gri Triko (Hazır)"])
    f_gray = load_default_fabric(fabric_choice)
else:
    uploaded = st.sidebar.file_uploader("Kumaş fotoğrafı yükle (.jpg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if bgr is not None:
            f_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

if f_gray is None:
    st.warning("Seçilen kumaş görseli bulunamadı. Önce analiz betiklerini çalıştırın veya görsel yükleyin.")
    st.stop()

st.sidebar.header("2. Örnekleme ve Niceleme Ayarları")
sampling_factor = st.sidebar.select_slider(
    "Sampling (Çözünürlük Düşürme Oranı)",
    options=[1, 2, 4, 8, 16, 32, 64],
    value=1,
    format_func=lambda x: "Orijinal (1/1)" if x == 1 else f"1/{x}",
)

bit_depth = st.sidebar.slider(
    "Quantization (Bit Derinliği)",
    min_value=1,
    max_value=8,
    value=8,
)

show_zoom = st.sidebar.checkbox("Yakınlaştırılmış (Zoom) Doku/Bant Görünümünü Göster", value=True)

# İşlemler
i_gray = load_reference_card(f_gray.shape)
r_div, ln_r = normalize_illumination(f_gray, i_gray)

target_for_degradation = st.sidebar.radio(
    "Sampling & Quantization Uygulanacak Katman",
    ["Normalize Edilmiş Yansıtma (r = f/i)", "Ham Gri Çekim (f)"],
)
base_img = r_div if target_for_degradation.startswith("Normalize") else f_gray

sampled_img = downsample_upsample(base_img, sampling_factor)
final_img = quantize_image(sampled_img, bit_depth)

# Sekmeler
tab1, tab2 = st.tabs(["1. Reklam & Katalog Çekimi Hata Analizi", "2. Aydınlatma Normalizasyonu (f, i, r, ln r)"])

with tab1:
    st.subheader("Reklam Çekimi ve Dijital Yayınlama Simülasyonu")
    st.markdown(
        "Reklam ve e-ticaret çekimlerinde **spot ışık açısı** ürünün gerçek tonunu bozarken, "
        "**düşük çözünürlük (sampling)** dokuma/triko detaylarını kaybettirir ve "
        "**düşük bit derinliği (quantization)** saten gibi parlak yüzeylerde yapay ton basamakları (*false contouring*) oluşturur."
    )

    # Otomatik Kalite Uyarısı
    warnings = []
    if sampling_factor >= 16:
        warnings.append(
            f"**Doku / İlmek Kaybı Riski (Sampling 1/{sampling_factor}):** İplik aralığı piksel çözünürlüğünün altına düştüğü için dokuma detayı bozuluyor ve kenarlar tırtıklaşıyor."
        )
    if bit_depth <= 3:
        warnings.append(
            f"**False Contouring (Ton Bantlaşması) Riski ({bit_depth}-bit):** Yumuşak parlaklık geçişlerinde yapay şeritler oluşuyor; katalog/reklam görselinde renk geçişi hatası görünür."
        )

    if warnings:
        for w in warnings:
            st.error(w)
    else:
        st.success(
            f"**Kabul Edilebilir Yayın Kalitesi (Sampling 1/{sampling_factor}, {bit_depth}-bit):** Doku sürekliliği ve ton geçişleri korunuyor."
        )

    col1, col2 = st.columns(2)
    with col1:
        st.image(base_img, caption="Referans Gri Yüzey (8-bit, 1/1)", use_container_width=True)
        if show_zoom:
            st.image(center_zoom(base_img), caption="Referans Yakın Plan (Zoom)", use_container_width=True)

    with col2:
        st.image(
            final_img,
            caption=f"Simüle Edilmiş Çıktı (Sampling: 1/{sampling_factor}, Bit: {bit_depth}-bit)",
            use_container_width=True,
        )
        if show_zoom:
            st.image(
                center_zoom(final_img),
                caption="Çıktı Yakın Plan (Doku Kaybı / Bantlaşma Kontrolü)",
                use_container_width=True,
            )

with tab2:
    st.subheader("Aydınlatma Ayrıştırma Adımları (Giriş ve Çıkışların Tamamı Görüntüdür)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.image(f_gray, caption="1. Ham Kumaş f(x,y)", use_container_width=True)
    with c2:
        st.image(i_gray, caption="2. Referans Aydınlatma i(x,y)", use_container_width=True)
    with c3:
        st.image(r_div, caption="3. Yansıtma r = f / i", use_container_width=True)
    with c4:
        st.image(ln_r, caption="4. Log Farkı ln r = ln f - ln i", use_container_width=True)
