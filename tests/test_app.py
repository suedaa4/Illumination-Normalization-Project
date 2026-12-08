"""Smoke tests: both pages run with every bundled dataset."""
import pytest
from streamlit.testing.v1 import AppTest

from fabriclight import samples

ROOT = samples.ROOT


@pytest.mark.parametrize("view", ["studio", "lab"])
def test_every_dataset_renders_without_errors(view):
    app = AppTest.from_file(str(ROOT / "views" / f"{view}.py"), default_timeout=60).run()
    assert not app.exception
    for option in app.selectbox[0].options:
        app.selectbox[0].set_value(option).run()
        assert not app.exception, option


def test_studio_labels_estimates_and_reference_mode():
    app = AppTest.from_file(str(ROOT / "views" / "studio.py"), default_timeout=60).run()
    assert any("approximation" in w.value for w in app.warning)
    app.selectbox[0].set_value("Synthetic fabric with gray card").run()
    assert any("Reference mode" in s.value for s in app.success)


def test_reset_restores_default_settings():
    app = AppTest.from_file(str(ROOT / "views" / "studio.py"), default_timeout=60).run()
    app.slider[0].set_value(20).run()
    app.button[0].click().run()
    assert not app.exception and app.slider[0].value == 8


def test_full_app_renders_with_brand_and_navigation():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception


def test_studio_upload_mode_waits_for_a_file():
    app = AppTest.from_file(str(ROOT / "views" / "studio.py"), default_timeout=60).run()
    app.radio[0].set_value("Upload").run()
    assert not app.exception and app.info
