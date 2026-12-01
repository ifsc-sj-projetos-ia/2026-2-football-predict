"""Testes da interface Streamlit."""

from streamlit.testing.v1 import AppTest

from football_predict.config import PROJECT_ROOT

APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"


def test_app_runs_without_errors():
    app = AppTest.from_file(str(APP_PATH))
    app.run()

    assert not app.exception


def test_app_title():
    app = AppTest.from_file(str(APP_PATH))
    app.run()

    assert app.title[0].value == "FootballPredict AI"


def test_app_displays_development_status():
    app = AppTest.from_file(str(APP_PATH))
    app.run()

    assert any("Projeto em desenvolvimento" in warning.value for warning in app.warning)
