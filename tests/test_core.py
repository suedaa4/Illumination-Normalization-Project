import cv2
import numpy as np
import pytest

from fabriclight import core, metrics, samples, synthetic


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def test_srgb_roundtrip_is_lossless_for_all_8bit_values():
    v = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.array_equal(core.encode(core.linearize(v)), v)


def test_division_recovers_reflectance_exactly():
    r = np.random.default_rng(0).uniform(0.1, 0.8, (32, 32)).astype(np.float32)
    i = np.tile(np.linspace(0.3, 1.0, 32, dtype=np.float32), (32, 1))
    np.testing.assert_allclose(core.divide(r * i, i), r, rtol=1e-5)


def test_log_method_equals_division():
    rng = np.random.default_rng(1)
    f = rng.uniform(0.05, 1, (40, 40)).astype(np.float32)
    i = rng.uniform(0.2, 1, (40, 40)).astype(np.float32)
    np.testing.assert_allclose(core.log_normalize(f, i)[0], core.divide(f, i), rtol=1e-5)


def test_black_pixels_and_black_reference_stay_finite():
    zero = np.zeros((8, 8), np.float32)
    assert np.isfinite(core.divide(zero, zero)).all()
    r, ln_r = core.log_normalize(zero, zero)
    assert np.isfinite(r).all() and np.isfinite(ln_r).all()


@pytest.mark.parametrize("bad", [
    np.zeros((0, 0), np.float32),
    np.full((4, 4), np.nan, np.float32),
    np.full((4, 4), -1, np.float32),
])
def test_invalid_arrays_are_rejected(bad):
    with pytest.raises(ValueError):
        core.divide(bad, bad)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        core.divide(np.ones((4, 4), np.float32), np.ones((4, 5), np.float32))


def test_decode_rejects_garbage_and_accepts_png():
    with pytest.raises(ValueError):
        core.decode_image(b"not an image")
    with pytest.raises(ValueError):
        core.decode_image(b"")
    assert core.decode_image(png(np.zeros((10, 12), np.uint8))).shape == (10, 12, 3)


def test_reference_with_wrong_aspect_ratio_is_rejected():
    with pytest.raises(ValueError):
        core.reference_illumination(np.full((100, 200, 3), 128, np.uint8), (100, 100))


def test_uniform_reference_is_flagged_and_changes_nothing():
    photo = synthetic.make_scene().photo
    ref = np.full(photo.shape, 122, np.uint8)
    illum, warnings = core.reference_illumination(ref, photo.shape[:2])
    assert any("uniform" in w for w in warnings)
    result = core.normalize(photo, illum)
    assert np.abs(result.gray_out.astype(int) - result.gray_in.astype(int)).max() <= 1


def test_reference_beats_estimate_beats_input_on_synthetic_truth():
    scene = synthetic.make_scene()
    illum, _ = core.reference_illumination(scene.reference, scene.photo.shape[:2])
    by_ref = core.normalize(scene.photo, illum)
    by_est = core.normalize(scene.photo, core.estimate_illumination(scene.photo, 0.08))
    err = lambda x: metrics.rmse(metrics.fit_scale(x, scene.reflectance), scene.reflectance)
    assert err(by_ref.reflectance) < err(by_est.reflectance) < err(by_ref.linear_in)
    assert err(by_ref.reflectance) < 0.02


def test_color_output_keeps_channel_ratios():
    photo = np.full((20, 20, 3), (60, 90, 150), np.uint8)
    illum = np.tile(np.linspace(0.5, 1, 20, dtype=np.float32), (20, 1))
    out = core.linearize(core.normalize(photo, illum).color_out)
    before = core.linearize(photo)
    np.testing.assert_allclose(out[..., 2] / out[..., 1], before[..., 2] / before[..., 1], rtol=0.03)


def test_quantization_levels():
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    for bits in range(1, 9):
        out = core.quantize(ramp, bits)
        assert len(np.unique(out)) == 2 ** bits
        assert out.min() == 0 and out.max() == 255
    assert np.array_equal(core.quantize(ramp, 8), ramp)
    with pytest.raises(ValueError):
        core.quantize(ramp, 0)


def test_sampling_keeps_shape_and_factor_one_is_identity():
    img = synthetic.make_scene().gray
    assert np.array_equal(core.sample(img, 1), img)
    assert core.sample(img, 8).shape == img.shape
    assert len(np.unique(core.sample(np.eye(64, dtype=np.uint8) * 255, 64))) == 1
    with pytest.raises(ValueError):
        core.sample(img, 0)


def test_metrics_on_identical_images():
    img = synthetic.make_scene().gray
    assert metrics.rmse(img, img) == 0
    assert metrics.psnr(img, img) == float("inf")
    assert metrics.ssim(img, img) == pytest.approx(1.0)


def test_demo_photos_load():
    for name in samples.FABRICS:
        img = samples.load_fabric(name)
        assert img.ndim == 3 and img.dtype == np.uint8
