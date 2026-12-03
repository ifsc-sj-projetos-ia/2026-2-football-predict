"""Testes do carregamento dos dados de treinamento e validação."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
)
from football_predict.model_data import (
    CLASS_IDS,
    load_split,
    load_training_data,
)


def test_load_training_data(model_features_dir):
    data = load_training_data(model_features_dir)

    assert data.train.X.shape == (60, 95)

    assert data.validation.X.shape == (12, 95)

    assert len(data.train.y) == 60

    assert len(data.validation.y) == 12

    assert list(data.train.X.columns) == list(FEATURE_COLUMNS)

    assert list(data.train.metadata.columns) == list(METADATA_COLUMNS)

    assert set(data.train.y) == set(CLASS_IDS)

    assert np.isfinite(data.train.X.to_numpy()).all()


def test_training_does_not_require_test_dataset(
    model_features_dir,
):
    test_path = model_features_dir / "test_features.csv"

    assert not test_path.exists()

    data = load_training_data(model_features_dir)

    assert len(data.train.X) == 60

    assert len(data.validation.X) == 12

    assert not test_path.exists()


def test_training_ignores_corrupted_test_dataset(
    model_features_dir,
):
    test_path = model_features_dir / "test_features.csv"

    test_path.write_text(
        "arquivo de teste inválido",
        encoding="utf-8",
    )

    data = load_training_data(model_features_dir)

    assert len(data.train.X) == 60

    assert len(data.validation.X) == 12


def test_split_sha256(model_features_dir):
    path = model_features_dir / "train_features.csv"

    split = load_split(
        path,
        2006,
        2019,
    )

    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    assert split.sha256 == expected


def test_metadata_and_target_are_not_model_features(
    model_features_dir,
):
    data = load_training_data(model_features_dir)

    forbidden = {
        *METADATA_COLUMNS,
        "target",
        "result",
        "home_goals",
        "away_goals",
    }

    assert forbidden.isdisjoint(data.train.X.columns)

    assert forbidden.isdisjoint(data.validation.X.columns)


def test_reject_missing_feature_column(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame = frame.drop(columns=["home_elo"])

    frame.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="Contrato de características",
    ):
        load_training_data(model_features_dir)


def test_reject_extra_feature_column(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame["home_goals"] = 2

    frame.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="Contrato de características",
    ):
        load_training_data(model_features_dir)


def test_reject_empty_dataset(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame.iloc[:0].to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="conjunto está vazio",
    ):
        load_training_data(model_features_dir)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("home_elo", np.nan, "valores ausentes"),
        ("home_elo", np.inf, "características numéricas inválidas"),
        ("home_elo", -np.inf, "características numéricas inválidas"),
        ("match_id", 0, "identificadores inválidos"),
        ("match_id", -1, "identificadores inválidos"),
        ("season", 2025, "temporadas fora do período"),
        ("target", 3, "classes de classificação inválidas"),
        ("target", -1, "classes de classificação inválidas"),
    ],
)
def test_reject_invalid_dataset_values(
    model_features_dir,
    column,
    value,
    message,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame.loc[0, column] = value

    frame.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match=message,
    ):
        load_training_data(model_features_dir)


def test_reject_duplicate_match_ids(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame.loc[1, "match_id"] = frame.loc[0, "match_id"]

    frame.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="identificadores duplicados",
    ):
        load_training_data(model_features_dir)


def test_reject_invalid_date(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame.loc[0, "date"] = "invalid"

    frame.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_training_data(model_features_dir)


def test_reject_unsorted_dates(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame.iloc[::-1].to_csv(
        path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="ordenados cronologicamente",
    ):
        load_training_data(model_features_dir)


def test_reject_missing_training_classes(
    model_features_dir,
):
    path = model_features_dir / "train_features.csv"

    frame = pd.read_csv(path)

    frame["target"] = 0

    frame.to_csv(path, index=False)

    with pytest.raises(
        ValueError,
        match="exemplos de todas as classes",
    ):
        load_training_data(model_features_dir)


def test_reject_overlap_between_match_ids(
    model_features_dir,
):
    train_path = model_features_dir / "train_features.csv"

    validation_path = model_features_dir / "validation_features.csv"

    train = pd.read_csv(train_path)

    validation = pd.read_csv(validation_path)

    validation.loc[0, "match_id"] = train.loc[0, "match_id"]

    validation.to_csv(
        validation_path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="partidas repetidas",
    ):
        load_training_data(model_features_dir)


def test_reject_overlapping_dates(
    model_features_dir,
):
    train_path = model_features_dir / "train_features.csv"

    validation_path = model_features_dir / "validation_features.csv"

    train = pd.read_csv(train_path)

    validation = pd.read_csv(validation_path)

    train.loc[
        train.index[-1],
        "date",
    ] = validation.loc[0, "date"]

    train.to_csv(
        train_path,
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="períodos sobrepostos",
    ):
        load_training_data(model_features_dir)
