"""Testes dos modelos e da execução completa do treinamento."""

import hashlib
import json
from functools import partial

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from football_predict import ml_training
from football_predict.feature_engineering import FEATURE_COLUMNS
from football_predict.ml_training import (
    CANDIDATE_PARAMETERS,
    SELECTION_METRIC,
    build_model,
)
from football_predict.model_data import load_training_data
from football_predict.model_metrics import (
    evaluate_model,
    predict_probabilities,
)


@pytest.mark.parametrize(
    ("name", "classifier_type"),
    [
        ("dummy_most_frequent", DummyClassifier),
        ("dummy_prior", DummyClassifier),
        ("logistic_regression", LogisticRegression),
        ("decision_tree", DecisionTreeClassifier),
        ("random_forest", RandomForestClassifier),
        ("xgboost", XGBClassifier),
    ],
)
def test_build_model(
    name,
    classifier_type,
):
    parameters = CANDIDATE_PARAMETERS[name][0]

    model = build_model(
        name,
        parameters,
    )

    assert isinstance(
        model.named_steps["classifier"],
        classifier_type,
    )

    if name == "logistic_regression":
        assert isinstance(
            model.named_steps["scaler"],
            StandardScaler,
        )
    else:
        assert "scaler" not in model.named_steps


def test_reject_unknown_model():
    with pytest.raises(
        ValueError,
        match="Modelo desconhecido",
    ):
        build_model(
            "unknown",
            {},
        )


def test_candidate_count():
    assert len(CANDIDATE_PARAMETERS) == 6

    total = sum(len(options) for options in CANDIDATE_PARAMETERS.values())

    assert total == 10


def test_dummy_strategies(
    model_features_dir,
):
    data = load_training_data(model_features_dir)

    frequent = build_model(
        "dummy_most_frequent",
        {"strategy": "most_frequent"},
    )

    prior = build_model(
        "dummy_prior",
        {"strategy": "prior"},
    )

    for model in (frequent, prior):
        model.fit(
            data.train.X,
            data.train.y,
        )

    frequent_probabilities = predict_probabilities(
        frequent,
        data.validation.X,
    )

    prior_probabilities = predict_probabilities(
        prior,
        data.validation.X,
    )

    np.testing.assert_allclose(
        frequent_probabilities[0],
        [1.0, 0.0, 0.0],
    )

    np.testing.assert_allclose(
        prior_probabilities[0],
        [0.5, 0.25, 0.25],
    )

    frequent_metrics = evaluate_model(
        frequent,
        data.validation.X,
        data.validation.y,
    )

    prior_metrics = evaluate_model(
        prior,
        data.validation.X,
        data.validation.y,
    )

    assert frequent_metrics["accuracy"] == (prior_metrics["accuracy"])

    assert prior_metrics["log_loss"] < (frequent_metrics["log_loss"])


def test_logistic_scaler_uses_only_training_data(
    model_features_dir,
):
    data = load_training_data(model_features_dir)

    model = build_model(
        "logistic_regression",
        {"C": 1.0},
    )

    model.fit(
        data.train.X,
        data.train.y,
    )

    scaler = model.named_steps["scaler"]

    expected_mean = data.train.X.mean(axis=0).to_numpy()

    np.testing.assert_allclose(
        scaler.mean_,
        expected_mean,
    )

    # Uma previsão não pode modificar a normalização.
    before = scaler.mean_.copy()

    predict_probabilities(
        model,
        data.validation.X,
    )

    np.testing.assert_array_equal(
        scaler.mean_,
        before,
    )


def test_complete_training_pipeline(
    model_features_dir,
    tmp_path,
    monkeypatch,
    capsys,
):
    models_dir = tmp_path / "models"

    report_path = tmp_path / "reports" / "validation_results.json"

    # Redireciona a execução para arquivos temporários.
    monkeypatch.setattr(
        ml_training,
        "train_models",
        partial(
            ml_training.train_models,
            features_dir=model_features_dir,
            models_dir=models_dir,
            report_path=report_path,
        ),
    )

    monkeypatch.setattr(
        ml_training,
        "ML_MODELS_DIR",
        models_dir,
    )

    monkeypatch.setattr(
        ml_training,
        "ML_REPORT_PATH",
        report_path,
    )

    ml_training.main()

    output = capsys.readouterr().out

    assert "Treinamento concluído" in output

    assert "Melhor modelo:" in output

    assert report_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["evaluation_split"] == "validation"

    assert report["test_used"] is False

    assert report["selection_metric"] == (SELECTION_METRIC)

    assert report["selection_direction"] == ("minimize")

    assert report["feature_count"] == 95

    assert report["feature_columns"] == list(FEATURE_COLUMNS)

    assert report["class_ids"] == [0, 1, 2]

    assert report["data"]["train"]["matches"] == 60

    assert report["data"]["validation"]["matches"] == 12

    assert set(report["models"]) == set(CANDIDATE_PARAMETERS)

    data = load_training_data(model_features_dir)

    for name, result in report["models"].items():
        artifact_path = models_dir / result["artifact"]["file"]

        assert artifact_path.is_file()

        expected_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

        assert result["artifact"]["sha256"] == (expected_sha)

        assert len(result["candidates"]) == len(CANDIDATE_PARAMETERS[name])

        best_candidate = min(
            result["candidates"],
            key=lambda candidate: (candidate["validation_metrics"][SELECTION_METRIC]),
        )

        assert result["selected_parameters"] == (best_candidate["parameters"])

        assert result["validation_metrics"] == (best_candidate["validation_metrics"])

        # Carrega exclusivamente o modelo criado neste teste.
        model = joblib.load(artifact_path)

        probabilities = predict_probabilities(
            model,
            data.validation.X,
        )

        assert probabilities.shape == (12, 3)

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(12),
        )

        assert np.isfinite(probabilities).all()

        metrics = evaluate_model(
            model,
            data.validation.X,
            data.validation.y,
        )

        for metric in (
            "accuracy",
            "f1_macro",
            "log_loss",
            "brier_score",
        ):
            assert metrics[metric] == pytest.approx(result["validation_metrics"][metric])

    expected_ranking = sorted(
        report["models"],
        key=lambda name: (
            report["models"][name]["validation_metrics"][SELECTION_METRIC],
            name,
        ),
    )

    assert report["ranking"] == expected_ranking

    assert report["best_model"] == (expected_ranking[0])

    assert report["baseline_comparison"]["improvement"] >= 0

    assert len(list(models_dir.glob("*.joblib"))) == 6


def test_training_rejects_invalid_data(
    model_features_dir,
    tmp_path,
):
    train_path = model_features_dir / "train_features.csv"

    train_path.write_text(
        "invalid",
        encoding="utf-8",
    )

    models_dir = tmp_path / "models"

    report_path = tmp_path / "results.json"

    with pytest.raises(
        ValueError,
        match="Contrato de características",
    ):
        ml_training.train_models(
            features_dir=model_features_dir,
            models_dir=models_dir,
            report_path=report_path,
        )

    assert not models_dir.exists()

    assert not report_path.exists()
