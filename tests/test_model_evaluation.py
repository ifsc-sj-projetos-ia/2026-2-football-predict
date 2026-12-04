"""Testes dos experimentos e da avaliação final dos classificadores."""

import numpy as np
import pandas as pd
import pytest

from football_predict import model_evaluation
from football_predict.config import SEQUENCE_LENGTH
from football_predict.dl_data import load_deep_learning_data
from football_predict.dl_training import train_deep_learning_models
from football_predict.evaluation_methods import (
    average_probabilities,
    classify_with_draw_multiplier,
    decision_metrics,
    feature_groups,
    fit_draw_multiplier,
    fit_temperature,
    grouped_permutation_importance,
    reliability_bins,
    temperature_scale,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    SEQUENCE_COLUMNS,
)
from football_predict.ml_training import build_model, train_models
from football_predict.model_evaluation import (
    evaluate_frozen_models,
    prepare_selection,
    read_json,
    sha256_file,
    validation_masks,
    verify_report_data,
)
from football_predict.model_metrics import calculate_metrics


@pytest.fixture
def probabilities():
    """Probabilidades artificiais para testes matemáticos."""

    return np.array(
        [
            [0.7, 0.2, 0.1],
            [0.4, 0.35, 0.25],
            [0.1, 0.2, 0.7],
        ]
    )


def create_sequences(directory, name):
    """Produz sequências válidas para um CSV artificial."""

    frame = pd.read_csv(directory / f"{name}_features.csv")

    size = len(frame)

    shape = (
        size,
        SEQUENCE_LENGTH,
        len(SEQUENCE_COLUMNS),
    )

    home = np.zeros(shape, dtype=np.float32)
    away = np.zeros(shape, dtype=np.float32)

    mask = np.zeros(
        (size, SEQUENCE_LENGTH),
        dtype=bool,
    )

    home[:, 0] = [2, 1, 3, 1]
    away[:, 0] = [1, 1, 1, 0]

    mask[:, 0] = True

    np.savez_compressed(
        directory / f"{name}_sequences.npz",
        match_ids=frame["match_id"].to_numpy(),
        target=frame["target"].to_numpy(),
        home_sequences=home,
        away_sequences=away,
        home_masks=mask,
        away_masks=mask.copy(),
    )


@pytest.fixture
def evaluation_features_dir(model_features_dir):
    """Distribui a validação artificial entre três temporadas."""

    path = model_features_dir / "validation_features.csv"

    frame = pd.read_csv(path)

    for index, season in enumerate((2020, 2021, 2022)):
        rows = frame.index[index * 4 : (index + 1) * 4]

        frame.loc[rows, "season"] = season

        frame.loc[rows, "date"] = (
            pd.date_range(
                start=f"{season}-04-01",
                periods=len(rows),
                freq="D",
            )
            .strftime("%Y-%m-%d")
            .to_numpy()
        )

    frame.to_csv(
        path,
        index=False,
    )

    for name in ("train", "validation"):
        create_sequences(
            model_features_dir,
            name,
        )

    return model_features_dir


def test_identity_temperature(probabilities):
    result = temperature_scale(
        probabilities,
        1.0,
    )

    np.testing.assert_allclose(
        result,
        probabilities,
    )


def test_temperature_softens_probabilities(probabilities):
    result = temperature_scale(
        probabilities,
        2.0,
    )

    assert result[0, 0] < probabilities[0, 0]

    assert result[0, 2] > probabilities[0, 2]

    np.testing.assert_allclose(
        result.sum(axis=1),
        np.ones(3),
    )


def test_temperature_preserves_class_order(probabilities):
    result = temperature_scale(
        probabilities,
        0.75,
    )

    np.testing.assert_array_equal(
        np.argmax(result, axis=1),
        np.argmax(probabilities, axis=1),
    )


@pytest.mark.parametrize(
    "temperature",
    [0, -1, np.inf, np.nan],
)
def test_reject_invalid_temperature(
    probabilities,
    temperature,
):
    with pytest.raises(
        ValueError,
        match="temperatura",
    ):
        temperature_scale(
            probabilities,
            temperature,
        )


def test_temperature_with_zero_probabilities():
    values = np.eye(3)

    result = temperature_scale(
        values,
        2.0,
    )

    assert np.isfinite(result).all()

    np.testing.assert_allclose(
        result.sum(axis=1),
        np.ones(3),
    )


def test_fit_temperature(probabilities):
    targets = np.array([0, 1, 2])

    fitted = fit_temperature(
        targets,
        probabilities,
    )

    calibrated = temperature_scale(
        probabilities,
        fitted["temperature"],
    )

    original_loss = calculate_metrics(
        targets,
        probabilities,
    )["log_loss"]

    calibrated_loss = calculate_metrics(
        targets,
        calibrated,
    )["log_loss"]

    assert calibrated_loss <= original_loss


def test_average_probabilities():
    first = np.array([[0.6, 0.2, 0.2]])

    second = np.array([[0.2, 0.4, 0.4]])

    result = average_probabilities([first, second])

    np.testing.assert_allclose(
        result,
        [[0.4, 0.3, 0.3]],
    )


def test_reject_empty_ensemble():
    with pytest.raises(
        ValueError,
        match="Nenhum classificador",
    ):
        average_probabilities([])


def test_reject_misaligned_ensemble():
    with pytest.raises(
        ValueError,
        match="dimensões incompatíveis",
    ):
        average_probabilities(
            [
                np.eye(3),
                np.array([[0.4, 0.3, 0.3]]),
            ]
        )


def test_draw_multiplier_does_not_change_probabilities(
    probabilities,
):
    original = probabilities.copy()

    predictions = classify_with_draw_multiplier(
        probabilities,
        1.3,
    )

    assert predictions.tolist() == [0, 1, 2]

    np.testing.assert_array_equal(
        probabilities,
        original,
    )


def test_default_decision_matches_argmax(probabilities):
    predictions = classify_with_draw_multiplier(
        probabilities,
    )

    np.testing.assert_array_equal(
        predictions,
        np.argmax(probabilities, axis=1),
    )


@pytest.mark.parametrize(
    "multiplier",
    [0, -1, np.inf, np.nan],
)
def test_reject_invalid_draw_multiplier(
    probabilities,
    multiplier,
):
    with pytest.raises(
        ValueError,
        match="multiplicador",
    ):
        classify_with_draw_multiplier(
            probabilities,
            multiplier,
        )


def test_adjusted_decision_metrics(probabilities):
    targets = np.array([0, 1, 2])

    original = decision_metrics(
        targets,
        probabilities,
    )

    adjusted = decision_metrics(
        targets,
        probabilities,
        1.3,
    )

    assert original["draw_recall"] == 0.0

    assert adjusted["draw_recall"] == 1.0

    assert adjusted["accuracy"] == 1.0

    assert adjusted["f1_macro"] > original["f1_macro"]


def test_fit_draw_multiplier(probabilities):
    targets = np.array([0, 1, 2])

    fitted = fit_draw_multiplier(
        targets,
        probabilities,
    )

    metrics = decision_metrics(
        targets,
        probabilities,
        fitted["multiplier"],
    )

    assert metrics["f1_macro"] == 1.0


def test_reliability_bins():
    targets = [0, 1, 2]

    report = reliability_bins(
        targets,
        np.eye(3),
    )

    for rows in report.values():
        assert sum(row["count"] for row in rows) == 3

        for row in rows:
            assert row["mean_probability"] == row["observed_frequency"]


def test_reject_invalid_reliability_bins(probabilities):
    with pytest.raises(
        ValueError,
        match="intervalos",
    ):
        reliability_bins(
            [0, 1, 2],
            probabilities,
            bins=0,
        )


def test_feature_groups_cover_all_features():
    groups = feature_groups(FEATURE_COLUMNS)

    columns = [column for values in groups.values() for column in values]

    assert len(columns) == len(FEATURE_COLUMNS)

    assert set(columns) == set(FEATURE_COLUMNS)

    assert "elo_diff" in groups["elo"]

    assert "rest_days_diff" in groups["calendar"]


def test_unknown_feature_group():
    result = feature_groups(["unknown_feature"])

    assert result == {"other": ["unknown_feature"]}


def test_grouped_permutation_importance():
    X = pd.DataFrame(
        {
            "elo_diff": np.repeat(
                [-10, 0, 10],
                20,
            ),
            "home_history_matches": np.ones(60),
        }
    )

    y = np.repeat(
        [2, 1, 0],
        20,
    )

    model = build_model(
        "logistic_regression",
        {"C": 1.0},
    )

    model.fit(X, y)

    report = grouped_permutation_importance(
        model,
        X,
        y,
        repeats=3,
    )

    assert report["elo"]["mean_log_loss_increase"] > 0

    assert report["history"]["mean_log_loss_increase"] == pytest.approx(0)


def test_reject_invalid_importance_repeats():
    with pytest.raises(
        ValueError,
        match="repetições",
    ):
        grouped_permutation_importance(
            None,
            None,
            None,
            repeats=0,
        )


def test_validation_masks(evaluation_features_dir):
    data = load_deep_learning_data(evaluation_features_dir)

    adjustment, selection = validation_masks(data)

    assert adjustment.sum() == 8

    assert selection.sum() == 4

    assert not (adjustment & selection).any()


def test_reject_incomplete_validation(model_features_dir):
    for name in ("train", "validation"):
        create_sequences(
            model_features_dir,
            name,
        )

    data = load_deep_learning_data(model_features_dir)

    with pytest.raises(
        ValueError,
        match="temporadas de validação",
    ):
        validation_masks(data)


def test_reject_missing_selection(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_frozen_models(
            selection_path=tmp_path / "missing.json",
            final_path=tmp_path / "test.json",
        )


def test_complete_evaluation_pipeline(
    evaluation_features_dir,
    tmp_path,
    monkeypatch,
):
    """Treina, seleciona e avalia modelos usando dados artificiais."""

    features_dir = evaluation_features_dir

    models_dir = tmp_path / "models"

    ml_report = tmp_path / "ml.json"
    dl_report = tmp_path / "dl.json"

    selection_path = tmp_path / "selection.json"
    final_path = tmp_path / "test_results.json"

    train_models(
        features_dir=features_dir,
        models_dir=models_dir / "ml",
        report_path=ml_report,
    )

    train_deep_learning_models(
        features_dir=features_dir,
        models_dir=models_dir / "dl",
        report_path=dl_report,
        logs_dir=tmp_path / "logs",
        epochs=1,
        batch_size=16,
        patience=1,
        verbose=0,
    )

    # A seleção deve funcionar mesmo com um teste inválido.
    test_path = features_dir / "test_features.csv"

    test_path.write_text(
        "invalid",
        encoding="utf-8",
    )

    selection = prepare_selection(
        features_dir=features_dir,
        models_dir=models_dir,
        ml_report_path=ml_report,
        dl_report_path=dl_report,
        selection_path=selection_path,
        final_path=final_path,
    )

    assert selection["test_used"] is False

    assert len(selection["candidates"]) == 22

    assert selection["adjustment_matches"] == 8

    assert selection["selection_matches"] == 4

    assert selection["selected_model"] == selection["ranking"][0]

    assert len(list((models_dir / "evaluation").glob("*.joblib"))) == 5

    assert not final_path.exists()

    assert test_path.read_text(encoding="utf-8") == "invalid"

    assert read_json(selection_path) == selection

    frozen_sha = sha256_file(selection_path)

    # Confirma que relatórios incompatíveis são rejeitados.
    data = load_deep_learning_data(features_dir)

    altered = read_json(ml_report)

    altered["data"]["train"]["sha256"] = "invalid"

    with pytest.raises(
        ValueError,
        match="Dataset tabular incompatível",
    ):
        verify_report_data(
            altered,
            data,
            sequential=False,
        )

    # Somente agora são disponibilizados os dados válidos de teste.
    frame = pd.read_csv(features_dir / "validation_features.csv")

    frame["match_id"] += 2000

    frame["season"] += 3

    frame["date"] = (pd.to_datetime(frame["date"]) + pd.DateOffset(years=3)).dt.strftime("%Y-%m-%d")

    frame.to_csv(
        test_path,
        index=False,
    )

    create_sequences(
        features_dir,
        "test",
    )

    # A avaliação deve rejeitar artefatos modificados.
    artifact = models_dir / "ml" / "random_forest.joblib"

    original_bytes = artifact.read_bytes()

    artifact.write_bytes(original_bytes + b"invalid")

    with pytest.raises(
        ValueError,
        match="Artefato incompatível",
    ):
        evaluate_frozen_models(
            features_dir=features_dir,
            models_dir=models_dir,
            selection_path=selection_path,
            final_path=final_path,
        )

    artifact.write_bytes(original_bytes)

    def forbidden_training(*args, **kwargs):
        raise AssertionError("A avaliação final não pode treinar modelos.")

    monkeypatch.setattr(
        model_evaluation,
        "train_extra_models",
        forbidden_training,
    )

    monkeypatch.setattr(
        model_evaluation,
        "build_model",
        forbidden_training,
    )

    final = evaluate_frozen_models(
        features_dir=features_dir,
        models_dir=models_dir,
        selection_path=selection_path,
        final_path=final_path,
    )

    assert final["test_used"] is True

    assert final["models_retrained_on_test"] is False

    assert final["selected_model"] == selection["selected_model"]

    assert final["selection_ranking"] == selection["ranking"]

    assert final["selection_sha256"] == frozen_sha

    assert sha256_file(selection_path) == frozen_sha

    assert final["data"]["test"]["matches"] == 12

    assert len(final["test_metrics"]) == 22

    assert set(final["selected_model_by_season"]) == {"2023", "2024", "2025"}

    assert read_json(final_path) == final

    for name, metrics in final["test_metrics"].items():
        assert name in selection["candidates"]

        assert 0 <= metrics["accuracy"] <= 1

        assert 0 <= metrics["brier_score"] <= 2

        assert np.isfinite(metrics["log_loss"])

        assert sum(sum(row) for row in metrics["confusion_matrix"]) == 12

    # A seleção não pode ser alterada após a avaliação final.
    with pytest.raises(
        RuntimeError,
        match="avaliação final",
    ):
        prepare_selection(
            features_dir=features_dir,
            models_dir=models_dir,
            ml_report_path=ml_report,
            dl_report_path=dl_report,
            selection_path=selection_path,
            final_path=final_path,
        )

    with pytest.raises(
        RuntimeError,
        match="avaliação final",
    ):
        evaluate_frozen_models(
            features_dir=features_dir,
            models_dir=models_dir,
            selection_path=selection_path,
            final_path=final_path,
        )
