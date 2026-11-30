from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_local_app_requires_explicit_fit_and_loads_real_tree_controls():
    page = Path(__file__).resolve().parents[1] / "observatory_app.py"
    app = AppTest.from_file(str(page)).run(timeout=90)
    assert not app.exception
    assert "Tree Observatory" in app.title[0].value
    assert len(app.button) == 1
    app.button[0].click().run(timeout=120)
    assert not app.exception
    assert len(app.selectbox) == 3
    assert len(app.number_input) == 6  # week, stage, four historical sales inputs
    assert "P10 is not trained" in app.caption[1].value
