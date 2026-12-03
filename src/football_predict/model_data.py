"""Carregamento e validação dos dados utilizados pelos classificadores."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from football_predict.config import (
    CLASS_LABELS,
    FEATURES_DIR,
    FIRST_SEASON,
    TRAIN_END_SEASON,
    VALIDATION_END_SEASON,
)
from football_predict.data_preprocessing import parse_integer
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
)

CLASS_IDS = tuple(sorted(CLASS_LABELS))


@dataclass
class ModelSplit:
    """Conjunto de características, alvos e metadados."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    sha256: str


@dataclass
class TrainingData:
    """Conjuntos utilizados durante o desenvolvimento dos modelos."""

    train: ModelSplit
    validation: ModelSplit


def load_split(
    path: Path,
    first_season: int,
    last_season: int,
) -> ModelSplit:
    """Carrega e valida um conjunto tabular de características."""

    content = path.read_bytes()

    frame = pd.read_csv(BytesIO(content))

    expected_columns = [
        *METADATA_COLUMNS,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    if list(frame.columns) != expected_columns:
        raise ValueError(f"Contrato de características incompatível: {path.name}")

    if frame.empty:
        raise ValueError(f"O conjunto está vazio: {path.name}")

    if frame.isna().any().any():
        raise ValueError(f"O conjunto possui valores ausentes: {path.name}")

    frame["match_id"] = parse_integer(
        frame["match_id"],
        "match_id",
    )

    frame["season"] = parse_integer(
        frame["season"],
        "season",
    )

    frame[TARGET_COLUMN] = parse_integer(
        frame[TARGET_COLUMN],
        TARGET_COLUMN,
    )

    if frame["match_id"].le(0).any():
        raise ValueError("Existem identificadores inválidos.")

    if not frame["match_id"].is_unique:
        raise ValueError("Existem identificadores duplicados.")

    if (
        not frame["season"]
        .between(
            first_season,
            last_season,
        )
        .all()
    ):
        raise ValueError(f"Existem temporadas fora do período permitido: {path.name}")

    frame["date"] = pd.to_datetime(
        frame["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    if frame["date"].isna().any():
        raise ValueError("Existem datas inválidas.")

    if not frame["date"].is_monotonic_increasing:
        raise ValueError("Os dados não estão ordenados cronologicamente.")

    X = frame.loc[:, list(FEATURE_COLUMNS)].apply(
        pd.to_numeric,
        errors="raise",
    )

    X = X.astype("float64")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Existem características numéricas inválidas.")

    y = frame[TARGET_COLUMN].copy()

    if not y.isin(CLASS_IDS).all():
        raise ValueError("Existem classes de classificação inválidas.")

    metadata = frame.loc[
        :,
        list(METADATA_COLUMNS),
    ].copy()

    return ModelSplit(
        X=X,
        y=y,
        metadata=metadata,
        sha256=hashlib.sha256(content).hexdigest(),
    )


def load_training_data(
    features_dir: Path = FEATURES_DIR,
) -> TrainingData:
    """Carrega somente treinamento e validação, preservando o teste."""

    train = load_split(
        features_dir / "train_features.csv",
        FIRST_SEASON,
        TRAIN_END_SEASON,
    )

    validation = load_split(
        features_dir / "validation_features.csv",
        TRAIN_END_SEASON + 1,
        VALIDATION_END_SEASON,
    )

    if set(train.y.unique()) != set(CLASS_IDS):
        raise ValueError("O treinamento deve possuir exemplos de todas as classes.")

    train_ids = set(train.metadata["match_id"])

    validation_ids = set(validation.metadata["match_id"])

    if train_ids.intersection(validation_ids):
        raise ValueError("Existem partidas repetidas entre treinamento e validação.")

    if train.metadata["date"].max() >= validation.metadata["date"].min():
        raise ValueError("Treinamento e validação possuem períodos sobrepostos.")

    return TrainingData(
        train=train,
        validation=validation,
    )
