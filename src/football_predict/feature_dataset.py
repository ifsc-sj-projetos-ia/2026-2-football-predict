"""Geração dos conjuntos tabulares e sequenciais de treinamento."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from football_predict.config import (
    CLEAN_MATCHES_PATH,
    ELO_HOME_ADVANTAGE,
    ELO_INITIAL_RATING,
    ELO_K_FACTOR,
    FEATURES_AUDIT_PATH,
    FEATURES_DIR,
    FIRST_SEASON,
    HEAD_TO_HEAD_WINDOW,
    LAST_SEASON,
    ROLLING_WINDOWS,
    SEQUENCE_LENGTH,
    TRAIN_END_SEASON,
    VALIDATION_END_SEASON,
    VENUE_WINDOW,
)
from football_predict.data_preprocessing import (
    validate_season_coverage,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    SEQUENCE_COLUMNS,
    TARGET_COLUMN,
    FeatureData,
    build_features,
)


def split_indices(
    frame: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Divide cronologicamente as partidas por temporada."""

    seasons = frame["season"]

    masks = {
        "train": seasons.between(
            FIRST_SEASON,
            TRAIN_END_SEASON,
        ),
        "validation": seasons.between(
            TRAIN_END_SEASON + 1,
            VALIDATION_END_SEASON,
        ),
        "test": seasons.between(
            VALIDATION_END_SEASON + 1,
            LAST_SEASON,
        ),
    }

    partitions = {name: np.flatnonzero(mask.to_numpy()) for name, mask in masks.items()}

    for name, indices in partitions.items():
        if len(indices) == 0:
            raise ValueError(f"O conjunto {name} está vazio.")

    combined = np.concatenate(list(partitions.values()))

    if len(combined) != len(frame):
        raise ValueError("Existem partidas fora dos conjuntos definidos.")

    if len(np.unique(combined)) != len(frame):
        raise ValueError("Existem partidas repetidas entre os conjuntos.")

    train = frame.iloc[partitions["train"]]

    validation = frame.iloc[partitions["validation"]]

    test = frame.iloc[partitions["test"]]

    if not (
        train["date"].max() < validation["date"].min()
        and validation["date"].max() < test["date"].min()
    ):
        raise ValueError("Os conjuntos não respeitam a ordem cronológica.")

    return partitions


def validate_feature_data(data: FeatureData) -> None:
    """Verifica o alinhamento dos dados produzidos."""

    size = len(data.frame)

    expected_columns = [
        *METADATA_COLUMNS,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    if list(data.frame.columns) != expected_columns:
        raise ValueError("O dataset não corresponde ao contrato de características.")

    if not data.frame["match_id"].is_unique:
        raise ValueError("Existem identificadores duplicados nas características.")

    if not data.frame["date"].is_monotonic_increasing:
        raise ValueError("As características não estão ordenadas cronologicamente.")

    expected_sequence_shape = (
        size,
        SEQUENCE_LENGTH,
        len(SEQUENCE_COLUMNS),
    )

    expected_mask_shape = (
        size,
        SEQUENCE_LENGTH,
    )

    for sequences in (
        data.home_sequences,
        data.away_sequences,
    ):
        if sequences.shape != expected_sequence_shape:
            raise ValueError("As sequências possuem dimensões incompatíveis.")

        if not np.isfinite(sequences).all():
            raise ValueError("Existem valores inválidos nas sequências.")

    for mask in (
        data.home_masks,
        data.away_masks,
    ):
        if mask.shape != expected_mask_shape:
            raise ValueError("As máscaras possuem dimensões incompatíveis.")

        if mask.dtype != np.dtype(bool):
            raise ValueError("As máscaras devem possuir valores booleanos.")

        if ((~mask[:, :-1]) & mask[:, 1:]).any():
            raise ValueError("As máscaras não respeitam o preenchimento à direita.")

    if not np.all(data.home_sequences[~data.home_masks] == 0):
        raise ValueError("O preenchimento das sequências do mandante é inválido.")

    if not np.all(data.away_sequences[~data.away_masks] == 0):
        raise ValueError("O preenchimento das sequências do visitante é inválido.")

    features = data.frame.loc[
        :,
        list(FEATURE_COLUMNS),
    ]

    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Existem características tabulares inválidas.")


def export_feature_datasets(
    data: FeatureData,
    destination: Path = FEATURES_DIR,
    audit_path: Path = FEATURES_AUDIT_PATH,
    source_sha256: str | None = None,
) -> dict:
    """Exporta os conjuntos e o relatório de características."""

    validate_feature_data(data)

    partitions = split_indices(data.frame)

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_details = {}

    for name, indices in partitions.items():
        subset = data.frame.iloc[indices].copy()

        csv_path = destination / f"{name}_features.csv"

        sequence_path = destination / f"{name}_sequences.npz"

        subset.to_csv(
            csv_path,
            index=False,
            date_format="%Y-%m-%d",
        )

        np.savez_compressed(
            sequence_path,
            match_ids=subset["match_id"].to_numpy(dtype=np.int64),
            target=subset[TARGET_COLUMN].to_numpy(dtype=np.int64),
            home_sequences=data.home_sequences[indices],
            away_sequences=data.away_sequences[indices],
            home_masks=data.home_masks[indices],
            away_masks=data.away_masks[indices],
        )

        split_details[name] = {
            "matches": len(subset),
            "first_season": int(subset["season"].min()),
            "last_season": int(subset["season"].max()),
            "first_date": subset["date"].min().strftime("%Y-%m-%d"),
            "last_date": subset["date"].max().strftime("%Y-%m-%d"),
            "tabular_file": csv_path.name,
            "sequence_file": sequence_path.name,
            "sequence_shape": [
                len(subset),
                SEQUENCE_LENGTH,
                len(SEQUENCE_COLUMNS),
            ],
        }

    train = data.frame.iloc[partitions["train"]]

    report = {
        "schema_version": 1,
        "source_clean_sha256": source_sha256,
        "matches": len(data.frame),
        "feature_count": len(FEATURE_COLUMNS),
        "total_tabular_columns": len(data.frame.columns),
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "sequence_columns": list(SEQUENCE_COLUMNS),
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_padding": "right",
        "mask_true_means": "real historical match",
        "rolling_windows": list(ROLLING_WINDOWS),
        "venue_window": VENUE_WINDOW,
        "head_to_head_window": HEAD_TO_HEAD_WINDOW,
        "elo": {
            "initial_rating": ELO_INITIAL_RATING,
            "k_factor": ELO_K_FACTOR,
            "home_advantage": ELO_HOME_ADVANTAGE,
        },
        "training_history": {
            "home_without_previous_matches": int(train["home_history_matches"].eq(0).sum()),
            "away_without_previous_matches": int(train["away_history_matches"].eq(0).sum()),
        },
        "splits": split_details,
        "known_limitations": [
            "As características utilizam somente partidas da Série A.",
            "Todos os resultados do mesmo dia são incorporados após as previsões.",
            "O Elo é preservado entre temporadas.",
            "A classificação é reiniciada em cada temporada.",
            "A classificação não inclui punições administrativas.",
            "Os participantes de cada temporada são tratados como informação prévia.",
            "A ausência de histórico é representada por contadores e máscaras.",
        ],
    }

    audit_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return report


def main() -> None:
    """Executa a engenharia de características pela linha de comando."""

    matches = pd.read_csv(
        CLEAN_MATCHES_PATH,
        parse_dates=["date"],
    )

    validate_season_coverage(matches)

    print("Construindo características históricas...")

    data = build_features(matches)

    source_sha256 = hashlib.sha256(CLEAN_MATCHES_PATH.read_bytes()).hexdigest()

    report = export_feature_datasets(
        data,
        source_sha256=source_sha256,
    )

    print("Engenharia de características concluída.")

    print(f"Partidas processadas: {report['matches']}")

    print(f"Características numéricas: {report['feature_count']}")

    for name, details in report["splits"].items():
        print(f"{name}: {details['matches']} partidas")

    print(f"Datasets disponíveis em: {FEATURES_DIR}")
    print(f"Auditoria disponível em: {FEATURES_AUDIT_PATH}")


if __name__ == "__main__":
    main()
