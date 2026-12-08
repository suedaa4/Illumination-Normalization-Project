"""Product Studio: correct uneven lighting in a product photograph."""
import numpy as np
import streamlit as st

import ui
from fabriclight import core, metrics, samples, synthetic

SYNTHETIC = "Synthetic fabric with gray card"
DEFAULTS = {"method": "Direct division", "keep_color": True, "smoothness": 8,
            "use_reference": True}


def reset() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


for key, value in DEFAULTS.items():
    # Re-assigning keeps a value alive while its widget is not on screen.
    st.session_state[key] = st.session_state.get(key, value)

ui.header("Product Studio", "Even out lighting in advertising and e-commerce product photographs.")

photo, reference, name = None, None, "product"

with st.sidebar:
    ui.group("Photograph")
    source = st.radio("Source", ["Demo example", "Upload"], horizontal=True)
    if source == "Demo example":
        demo = st.selectbox("Example", [*samples.FABRICS, SYNTHETIC])

try:
    if source == "Demo example":
        if demo == SYNTHETIC:
            scene = synthetic.make_scene(size=512)
            photo, reference, name = scene.photo, scene.reference, "synthetic"
        else:
            photo, name = samples.load_fabric(demo), demo.lower().replace(" ", "_")
    else:
        types = ["jpg", "jpeg", "png"]
        left, right = st.columns(2)
        upload = left.file_uploader("1 · Product photo (required)", type=types)
        card = right.file_uploader("2 · Matching gray reference (optional)", type=types)
        with st.expander("How to photograph the gray reference card", expanded=upload is None):
            st.markdown(
                "1. Use a **flat, matte, neutral gray** card that **fills the whole frame**.\n"
                "2. Keep the **same lamp and camera position** as for the product.\n"
                "3. **Lock exposure, focus and white balance**, and do not crop either photo.\n"
                "4. Avoid glare and your own shadow on the card.")
        if upload:
            photo, name = core.decode_image(upload.getvalue()), upload.name.rsplit(".", 1)[0]
        if card:
            reference = core.decode_image(card.getvalue())
except ValueError as error:
    st.error(str(error))
    st.stop()

if photo is None:
    st.info("Drop a product photo into the first box, or switch to a demo example.")
    st.stop()

with st.sidebar:
    ui.group("Correction")
    method = st.radio("Method", ["Direct division", "Logarithmic"], key="method")
    use_reference = reference is not None
    if use_reference and source == "Upload":
        use_reference = st.toggle("Use the gray reference", key="use_reference")

    ui.group("Illumination estimate")
    if use_reference:
        st.caption("Not used: illumination is measured from the gray card.")
        sigma = st.session_state["smoothness"] / 100
    else:
        percent = st.slider("Smoothness (% of longer side)", 2, 30, key="smoothness")
        sigma = percent / 100
        st.caption(f"Blur radius σ ≈ {sigma * max(photo.shape[:2]):.0f} px. "
                   "**Lower** follows tight shadows but also flattens real fabric pattern. "
                   "**Higher** removes only broad light falloff.")

    ui.group("Output")
    keep_color = st.toggle("Keep colour", key="keep_color",
                           help="Applies the same brightness gain to red, green and blue.")
    st.button("Reset to defaults", on_click=reset, width="stretch")

try:
    warnings = []
    if use_reference:
        illumination, warnings = core.reference_illumination(reference, photo.shape[:2])
    else:
        illumination = core.estimate_illumination(photo, sigma)
    result = core.normalize(photo, illumination, "log" if method == "Logarithmic" else "division")
except ValueError as error:
    st.error(str(error))
    st.stop()

if use_reference:
    st.success("**Reference mode.** Illumination is measured from the gray card photo.")
else:
    st.warning("**Estimated illumination (approximation).** No gray reference is used, so lighting "
               "is guessed from the photo. Real tone changes can be removed along with shading.")
for message in warnings:
    st.warning(message)

before = photo if keep_color else result.gray_in
after = result.color_out if keep_color else result.gray_out

tab_compare, tab_map, tab_report = st.tabs(["Before / after", "Illumination map", "Report"])
with tab_compare:
    ui.compare(before, after)

with tab_map:
    title = "Measured i (gray card)" if use_reference else "Estimated i"
    # Narrow portrait figures so the colour scale stays on screen.
    portrait = photo.shape[0] > photo.shape[1]
    holder = st.columns([1, 3, 1])[1] if portrait else st.container()
    with holder:
        ui.plot(ui.illumination_figure({title: result.illumination},
                                       ("Input, grayscale", result.gray_in)))
    st.caption("Measured from the reference photo." if use_reference
               else "Estimated: a smoothed version of the photo, not a measurement.")

with tab_report:
    ui.metric_cards(metrics.nonuniformity(result.gray_in), metrics.nonuniformity(result.gray_out),
                    metrics.texture_correlation(result.gray_in, result.gray_out),
                    result.clipped_share)
    st.caption("These describe the change. Without ground truth they cannot prove that the result "
               "is the true reflectance.")
    ui.plot(ui.histogram_figure({"Before": result.gray_in, "After": result.gray_out}))

left, middle, _ = st.columns([1, 1, 2])
left.download_button("Download corrected image", ui.png_bytes(after),
                     f"{name}_corrected.png", "image/png", type="primary", width="stretch")
peak = max(float(np.max(result.illumination)), core.EPS)
middle.download_button("Download illumination map",
                       ui.png_bytes(core.encode(result.illumination / peak)),
                       f"{name}_illumination.png", "image/png", width="stretch")
