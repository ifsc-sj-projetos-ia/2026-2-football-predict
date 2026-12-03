"""Testes do carregamento e treinamento das redes neurais."""

import hashlib
import json
from functools import partial

import numpy as np
import pandas as pd
import pytest
from tensorflow import keras

from football_predict import dl_training
from football_predict.config import SEQUENCE_LENGTH
from football_predict.dl_data import (
    load_deep_learning_data,
    validate_sequence,
)
from football_predict.dl_training import (
    MODEL_NAMES,
    build_model,
    evaluate_network,
    make_dataset,
)
from football_predict.feature_engineering import SEQUENCE_COLUMNS


@pytest.fixture
def deep_learning_features_dir(model_features_dir):
    """Adiciona sequências artificiais aos dados tabulares existentes."""

    for name in ("train", "validation"):
        frame = pd.read_csv(model_features_dir / f"{name}_features.csv")

        size = len(frame)

        shape = (
            size,
            SEQUENCE_LENGTH,
            len(SEQUENCE_COLUMNS),
        )

        home = np.zeros(shape, dtype=np.float32)
        away = np.zeros(shape, dtype=np.float32)

        masks = np.zeros(
            (size, SEQUENCE_LENGTH),
            dtype=bool,
        )

        for index in range(1, size):
            count = index % SEQUENCE_LENGTH + 1

            home[index, :count] = [2, 1, 3, 1]
            away[index, :count] = [1, 1, 1, 0]

            masks[index, :count] = True

        np.savez_compressed(
            model_features_dir / f"{name}_sequences.npz",
            match_ids=frame["match_id"].to_numpy(),
            target=frame["target"].to_numpy(),
            home_sequences=home,
            away_sequences=away,
            home_masks=masks,
            away_masks=masks.copy(),
        )

    return model_features_dir


@pytest.fixture
def valid_sequence():
    """Sequência com duas partidas reais."""

    sequence = np.zeros(
        (1, SEQUENCE_LENGTH, len(SEQUENCE_COLUMNS)),
        dtype=np.float32,
    )

    mask = np.zeros(
        (1, SEQUENCE_LENGTH),
        dtype=bool,
    )

    sequence[0, 0] = [2, 1, 3, 1]
    sequence[0, 1] = [0, 0, 1, 0]

    mask[0, :2] = True

    return sequence, mask


def test_load_deep_learning_data(deep_learning_features_dir):
    data = load_deep_learning_data(deep_learning_features_dir)

    assert data.train.tabular.X.shape == (60, 95)
    assert data.validation.tabular.X.shape == (12, 95)

    assert data.train.home_sequences.shape == (60, 10, 4)
    assert data.validation.away_sequences.shape == (12, 10, 4)

    assert data.train.home_masks.shape == (60, 10)

    assert data.train.home_masks.dtype == np.dtype(bool)

    assert data.train.y.shape == (60,)

    expected_sha = hashlib.sha256(
        (deep_learning_features_dir / "train_sequences.npz").read_bytes()
    ).hexdigest()

    assert data.train.sequence_sha256 == expected_sha


def test_test_files_are_not_loaded(deep_learning_features_dir):
    for filename in ("test_features.csv", "test_sequences.npz"):
        (deep_learning_features_dir / filename).write_bytes(b"invalid")

    data = load_deep_learning_data(deep_learning_features_dir)

    assert len(data.train.y) == 60
    assert len(data.validation.y) == 12


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mlp", {"tabular"}),
        (
            "lstm",
            {
                "home_sequence",
                "away_sequence",
                "home_mask",
                "away_mask",
            },
        ),
        (
            "hybrid_lstm",
            {
                "tabular",
                "home_sequence",
                "away_sequence",
                "home_mask",
                "away_mask",
            },
        ),
    ],
)
def test_model_input_contract(
    deep_learning_features_dir,
    name,
    expected,
):
    data = load_deep_learning_data(deep_learning_features_dir)

    assert set(data.train.inputs_for(name)) == expected


def test_unknown_input_architecture(deep_learning_features_dir):
    data = load_deep_learning_data(deep_learning_features_dir)

    with pytest.raises(ValueError, match="Arquitetura desconhecida"):
        data.train.inputs_for("unknown")


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("match_ids", "Identificadores"),
        ("target", "Classes tabulares"),
    ],
)
def test_reject_misaligned_sequences(
    deep_learning_features_dir,
    field,
    message,
):
    path = deep_learning_features_dir / "train_sequences.npz"

    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}

    arrays[field][0] = 999

    np.savez_compressed(path, **arrays)

    with pytest.raises(ValueError, match=message):
        load_deep_learning_data(deep_learning_features_dir)


def test_reject_missing_sequence_key(deep_learning_features_dir):
    path = deep_learning_features_dir / "train_sequences.npz"

    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files if name != "home_masks"}

    np.savez_compressed(path, **arrays)

    with pytest.raises(
        ValueError,
        match="Contrato de dados sequenciais",
    ):
        load_deep_learning_data(deep_learning_features_dir)


def test_validate_real_sequence(valid_sequence):
    sequence, mask = valid_sequence

    validate_sequence(sequence, mask, size=1)


def test_validate_empty_history():
    sequence = np.zeros((1, SEQUENCE_LENGTH, len(SEQUENCE_COLUMNS)))

    mask = np.zeros(
        (1, SEQUENCE_LENGTH),
        dtype=bool,
    )

    validate_sequence(sequence, mask, size=1)


def test_reject_sequence_dimensions(valid_sequence):
    sequence, mask = valid_sequence

    with pytest.raises(ValueError, match="Dimensões incompatíveis"):
        validate_sequence(sequence[:, :-1], mask, size=1)


def test_reject_mask_dimensions(valid_sequence):
    sequence, mask = valid_sequence

    with pytest.raises(ValueError, match="Dimensões incompatíveis"):
        validate_sequence(sequence, mask[:, :-1], size=1)


def test_reject_non_boolean_masks(valid_sequence):
    sequence, mask = valid_sequence

    with pytest.raises(ValueError, match="booleanas"):
        validate_sequence(sequence, mask.astype(int), size=1)


def test_reject_non_numeric_sequences(valid_sequence):
    sequence, mask = valid_sequence

    with pytest.raises(ValueError, match="numéricas"):
        validate_sequence(sequence.astype(str), mask, size=1)


def test_reject_mask_gaps(valid_sequence):
    sequence, mask = valid_sequence

    mask[0, 4] = True

    with pytest.raises(ValueError, match="lacunas"):
        validate_sequence(sequence, mask, size=1)


def test_reject_invalid_padding(valid_sequence):
    sequence, mask = valid_sequence

    sequence[0, 5, 0] = 2

    with pytest.raises(ValueError, match="Preenchimento inválido"):
        validate_sequence(sequence, mask, size=1)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (0, np.inf, "valores não finitos"),
        (0, np.nan, "valores não finitos"),
        (0, -1, "gols inválidos"),
        (1, 1.5, "gols inválidos"),
        (2, 2, "pontuações inválidas"),
        (3, 2, "indicadores de mando"),
        (2, 0, "Pontuação incompatível"),
    ],
)
def test_reject_invalid_historical_values(
    valid_sequence,
    column,
    value,
    message,
):
    sequence, mask = valid_sequence

    sequence[0, 0, column] = value

    with pytest.raises(ValueError, match=message):
        validate_sequence(sequence, mask, size=1)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_network_output(deep_learning_features_dir, name):
    data = load_deep_learning_data(deep_learning_features_dir)

    model = build_model(name, data.train)

    probabilities = model(
        data.validation.inputs_for(name),
        training=False,
    ).numpy()

    assert probabilities.shape == (12, 3)

    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(12),
        atol=1e-6,
    )


def test_reject_unknown_model(deep_learning_features_dir):
    data = load_deep_learning_data(deep_learning_features_dir)

    with pytest.raises(ValueError, match="Arquitetura desconhecida"):
        build_model("unknown", data.train)


@pytest.mark.parametrize("name", ["mlp", "hybrid_lstm"])
def test_normalization_uses_training_data(
    deep_learning_features_dir,
    name,
):
    data = load_deep_learning_data(deep_learning_features_dir)

    model = build_model(name, data.train)

    normalizer = model.get_layer("tabular_normalization")

    expected_mean = data.train.tabular.X.mean().to_numpy()

    expected_variance = data.train.tabular.X.var(ddof=0).to_numpy()

    np.testing.assert_allclose(
        np.asarray(normalizer.mean).reshape(-1),
        expected_mean,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        np.asarray(normalizer.variance).reshape(-1),
        expected_variance,
        atol=1e-6,
    )


@pytest.mark.parametrize("name", ["lstm", "hybrid_lstm"])
def test_masked_values_do_not_change_predictions(
    deep_learning_features_dir,
    name,
):
    data = load_deep_learning_data(deep_learning_features_dir)

    model = build_model(name, data.train)

    original = data.validation.inputs_for(name)

    modified = {key: value.copy() for key, value in original.items()}

    modified["home_sequence"][~modified["home_mask"]] = 100
    modified["away_sequence"][~modified["away_mask"]] = 100

    expected = model(original, training=False).numpy()
    observed = model(modified, training=False).numpy()

    np.testing.assert_allclose(
        observed,
        expected,
        atol=1e-6,
    )


def test_dataset_batches(deep_learning_features_dir):
    data = load_deep_learning_data(deep_learning_features_dir)

    dataset = make_dataset(
        data.train,
        "hybrid_lstm",
        batch_size=8,
    )

    inputs, targets = next(iter(dataset))

    assert inputs["tabular"].shape == (8, 95)
    assert inputs["home_sequence"].shape == (8, 10, 4)
    assert inputs["home_mask"].shape == (8, 10)

    assert targets.shape == (8,)


@pytest.mark.parametrize(
    "parameters",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"patience": -1},
    ],
)
def test_reject_invalid_training_configuration(parameters):
    with pytest.raises(ValueError, match="treinamento inválida"):
        dl_training.train_deep_learning_models(**parameters)


def test_complete_deep_learning_pipeline(
    deep_learning_features_dir,
    tmp_path,
    monkeypatch,
    capsys,
):
    models_dir = tmp_path / "models"
    report_path = tmp_path / "validation_results.json"
    logs_dir = tmp_path / "logs"

    monkeypatch.setattr(
        dl_training,
        "train_deep_learning_models",
        partial(
            dl_training.train_deep_learning_models,
            features_dir=deep_learning_features_dir,
            models_dir=models_dir,
            report_path=report_path,
            logs_dir=logs_dir,
            epochs=2,
            batch_size=16,
            patience=1,
            verbose=0,
        ),
    )

    dl_training.main()

    output = capsys.readouterr().out

    assert "Ranking das redes neurais" in output
    assert "Melhor rede neural:" in output

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["test_used"] is False

    assert report["evaluation_split"] == "validation"

    assert report["class_ids"] == [0, 1, 2]

    assert report["data"]["train"]["matches"] == 60
    assert report["data"]["validation"]["matches"] == 12

    assert set(report["models"]) == set(MODEL_NAMES)

    assert len(list(models_dir.glob("*.keras"))) == 3

    data = load_deep_learning_data(deep_learning_features_dir)

    for name, result in report["models"].items():
        path = models_dir / result["artifact"]["file"]

        assert path.is_file()

        assert result["artifact"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

        assert 1 <= result["epochs_trained"] <= 2

        assert 1 <= result["best_epoch"] <= result["epochs_trained"]

        assert result["parameters"] > 0

        assert len(result["history"]["loss"]) == (result["epochs_trained"])

        model = keras.models.load_model(
            path,
            compile=False,
        )

        metrics = evaluate_network(
            model,
            data.validation,
            name,
        )

        for metric in ("accuracy", "f1_macro", "log_loss", "brier_score"):
            assert metrics[metric] == pytest.approx(
                result["validation_metrics"][metric],
                abs=1e-6,
            )

    expected_ranking = sorted(
        report["models"],
        key=lambda name: (
            report["models"][name]["validation_metrics"]["log_loss"],
            name,
        ),
    )

    assert report["ranking"] == expected_ranking
    assert report["best_model"] == expected_ranking[0]

    assert any(logs_dir.rglob("events.out.tfevents.*"))
