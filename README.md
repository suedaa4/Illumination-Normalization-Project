# FabricLight: Illumination Normalization for Product Photography

- Asiye Nur Tumanbey - 210212020
- Sueda Yaşar - 220218033

Removes uneven lighting from fabric and product photos using the image formation model
`f(x,y) = i(x,y) × r(x,y)`, with `r = f / i` or `ln r = ln f - ln i`, plus sampling and
quantization experiments.

## Windows setup (once, needs internet)

Python 3.11, in PowerShell, from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run (works offline)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open http://localhost:8501.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Layout

- `app.py`, `views/`, `ui.py`: Streamlit interface (Product Studio, Image Processing Lab)
- `fabriclight/`: processing, metrics, synthetic scenes, demo loading
- `tests/`: automated tests
- `assets/originals/`: the original photographs
- `cikti_saten/`, `cikti_kumas2/`: outputs of the first experiments

## Original experiment scripts

Kept unchanged as a record of how the saved outputs were made. The app does not import
them. **Running them overwrites those outputs**, and some use machine-specific input paths.

- `saten_analiz.py`: crops the satin image, converts it to grayscale and generates the
  first sampling and quantization outputs.
- `triko_kumas_analiz.py`: grayscale conversion, sampling and quantization for the knit
  fabric.
- `normalizasyon_ve_karsilastirma.py`: division and log-domain normalization with a
  reference image, plus comparison panels. Its reference was a flat screenshot, so it
  removes no shading.
- `son_adim_paneller_ve_log.py`: side-by-side panels and the log-difference image
  (`07_log_difference_ln_r.png`).
- `net_paneller_saten_triko.py`: stronger sampling and quantization levels with zoomed
  detail panels.

## Shooting a gray reference

Use a flat matte gray card that fills the frame, with the same lamp, camera position and
locked exposure and focus as the product photo.

## Known limitations

- The bundled fabric photos have no gray card photo, so their illumination is **estimated**.
  Large patterns or real tone changes can be removed along with shading.
- A flat card measures lamp unevenness, not the shadows cast by fabric folds.
- sRGB decoding only approximates linear light; phone tone mapping cannot be undone.
- `reference_screenshot.png` is a flat colour image, not a usable reference.
- RMSE, PSNR and SSIM for normalization are reported on synthetic data only.
