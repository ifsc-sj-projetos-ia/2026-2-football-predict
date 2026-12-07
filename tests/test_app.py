"""Testes da interface interativa do FootballPredict AI."""

import pytest
from streamlit.testing.v1 import AppTest

from football_predict import (
    prediction_features,
    prediction_service,
)
from football_predict.config import PROJECT_ROOT
from football_predict.feature_engineering import validate_matches
from football_predict.prediction_service import PredictionResult

APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
CLOUD_APP_PATH = PROJECT_ROOT / "app" / "cloud_app.py"


@pytest.fixture
def configured_app(
    historical_matches,
    monkeypatch,
):
    """Configura a aplicação sem depender dos modelos reais."""

    history = validate_matches(historical_matches)

    monkeypatch.setattr(
        prediction_features,
        "load_history",
        lambda: history,
    )

    def fake_prediction(snapshot, selection, names):
        results = {}

        for name in names:
            results[name] = PredictionResult(
                model=name,
                probabilities={
                    0: 0.4,
                    1: 0.35,
                    2: 0.25,
                },
                most_likely_class=0,
                adjusted_class=(1 if name == selection["selected_model"] else None),
            )

        return results

    monkeypatch.setattr(
        prediction_service,
        "predict_match",
        fake_prediction,
    )

    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=30,
    )


def test_app_runs_without_errors(configured_app):
    configured_app.run()

    assert not configured_app.exception


def test_cloud_app_runs_after_preparation(configured_app, monkeypatch):
    """A entrada hospedada prepara os arquivos e inicia a mesma interface."""

    from football_predict import demo_setup

    calls = []

    monkeypatch.setattr(demo_setup, "prepare_demo_assets", lambda: calls.append(True))

    app = AppTest.from_file(str(CLOUD_APP_PATH), default_timeout=30)
    app.run()

    assert not app.exception
    assert app.title[0].value == "FootballPredict AI"
    assert calls == [True]


def test_app_title(configured_app):
    configured_app.run()

    assert configured_app.title[0].value == "FootballPredict AI"


def test_app_displays_selected_model(configured_app):
    configured_app.run()

    assert any("Modelo selecionado" in item.value for item in configured_app.success)


def test_prediction_page(configured_app):
    configured_app.run()

    configured_app.sidebar.radio[0].set_value("Previsão de partidas").run()

    assert not configured_app.exception

    assert any("Previsão de partidas" == item.value for item in configured_app.header)

    configured_app.button[0].click().run()

    assert not configured_app.exception

    assert any("Resultado mais provável" in item.value for item in configured_app.success)

    assert any("Política alternativa: Empate" in item.value for item in configured_app.info)

    assert any(item.value == "35.00%" for item in configured_app.metric)


def test_prediction_persists_after_policy_change(configured_app):
    """Preserva as probabilidades ao alternar a política."""

    configured_app.run()

    configured_app.sidebar.radio[0].set_value("Previsão de partidas").run()

    configured_app.button[0].click().run()

    before = [(item.label, item.value) for item in configured_app.metric]

    assert len(before) == 3

    policy = next(
        item
        for item in configured_app.radio
        if item.label == "Política de classificação do modelo principal"
    )

    policy.set_value("Política alternativa").run()

    assert not configured_app.exception
    assert not configured_app.error

    after = [(item.label, item.value) for item in configured_app.metric]

    assert before == after

    assert any(
        "Classificação pela política escolhida:** Empate" in item.value
        for item in configured_app.markdown
    )


def test_prediction_is_invalidated_when_models_change(configured_app):
    """Impede a exibição de resultados de uma seleção anterior."""

    configured_app.run()

    configured_app.sidebar.radio[0].set_value("Previsão de partidas").run()

    configured_app.button[0].click().run()

    assert any("Resultado mais provável" in item.value for item in configured_app.success)

    comparison = next(
        item
        for item in configured_app.multiselect
        if item.label == "Modelos adicionais para comparação"
    )

    comparison.set_value([]).run()

    assert not configured_app.exception
    assert not configured_app.error

    assert not any("Resultado mais provável" in item.value for item in configured_app.success)

    configured_app.button[0].click().run()

    assert not configured_app.exception
    assert not configured_app.error

    assert any("Resultado mais provável" in item.value for item in configured_app.success)


def test_team_analysis_page(configured_app):
    configured_app.run()

    configured_app.sidebar.radio[0].set_value("Análise das equipes").run()

    assert not configured_app.exception

    assert any(item.label == "Elo Rating" for item in configured_app.metric)


def test_performance_page(configured_app):
    configured_app.run()

    configured_app.sidebar.radio[0].set_value("Desempenho da IA").run()

    assert not configured_app.exception

    assert any(item.label == "Log Loss" for item in configured_app.metric)

    assert any("Modelo selecionado na validação" in item.value for item in configured_app.success)


def test_missing_history_is_handled(monkeypatch):
    def missing_history():
        raise FileNotFoundError("matches_clean.csv")

    monkeypatch.setattr(
        prediction_features,
        "load_history",
        missing_history,
    )

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=30,
    )

    app.run()

    app.sidebar.radio[0].set_value("Previsão de partidas").run()

    assert not app.exception

    assert any("arquivos necessários" in item.value for item in app.error)
