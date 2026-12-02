"""Testes da divisão cronológica e exportação dos datasets."""

import json

import numpy as np
import pandas as pd
import pytest

from football_predict.config import SEQUENCE_LENGTH
from football_predict.feature_dataset import (
    export_feature_datasets,
    split_indices,
    validate_feature_data,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    SEQUENCE_COLUMNS,
    build_features,
)


def test_chronological_split(historical_matches):
    data = build_features(historical_matches)

    partitions = split_indices(data.frame)

    assert partitions["train"].tolist() == [0, 1, 2, 3]

    assert partitions["validation"].tolist() == [4]

    assert partitions["test"].tolist() == [5]


def test_partitions_have_no_overlap(historical_matches):
    data = build_features(historical_matches)

    partitions = split_indices(data.frame)

    train = set(partitions["train"])

    validation = set(partitions["validation"])

    test = set(partitions["test"])

    assert not train.intersection(validation)

    assert not train.intersection(test)

    assert not validation.intersection(test)

    assert len(train | validation | test) == len(data.frame)


def test_reject_empty_partition(historical_matches):
    training_only = historical_matches.loc[historical_matches["season"] == 2019]

    data = build_features(training_only)

    with pytest.raises(
        ValueError,
        match="validation está vazio",
    ):
        split_indices(data.frame)


def test_reject_invalid_sequence_shape(
    historical_matches,
):
    data = build_features(historical_matches)

    data.home_sequences = data.home_sequences[:-1]

    with pytest.raises(
        ValueError,
        match="dimensões incompatíveis",
    ):
        validate_feature_data(data)


def test_reject_invalid_mask_shape(
    historical_matches,
):
    data = build_features(historical_matches)

    data.away_masks = data.away_masks[:-1]

    with pytest.raises(
        ValueError,
        match="máscaras possuem dimensões",
    ):
        validate_feature_data(data)


def test_reject_invalid_padding(historical_matches):
    data = build_features(historical_matches)

    data.home_sequences[0, 0, 0] = 1

    with pytest.raises(
        ValueError,
        match="preenchimento das sequências",
    ):
        validate_feature_data(data)


def test_reject_mask_with_gaps(historical_matches):
    data = build_features(historical_matches)

    data.home_masks[0, 1] = True

    with pytest.raises(
        ValueError,
        match="preenchimento à direita",
    ):
        validate_feature_data(data)


def test_previous_validation_results_can_update_test_history(
    historical_matches,
):
    data = build_features(historical_matches)

    # A última partida conhecida do Time A antes do teste
    # foi disputada no período de validação.
    test_index = split_indices(data.frame)["test"][0]

    sequence = data.away_sequences[test_index]

    mask = data.away_masks[test_index]

    real_matches = sequence[mask]

    np.testing.assert_array_equal(
        real_matches[-1],
        [1, 0, 3, 1],
    )


def test_export_feature_datasets(
    tmp_path,
    historical_matches,
):
    data = build_features(historical_matches)

    destination = tmp_path / "features"

    audit_path = tmp_path / "features_audit.json"

    report = export_feature_datasets(
        data,
        destination=destination,
        audit_path=audit_path,
    )

    expected_counts = {
        "train": 4,
        "validation": 1,
        "test": 1,
    }

    for name, count in expected_counts.items():
        csv_path = destination / f"{name}_features.csv"

        sequence_path = destination / f"{name}_sequences.npz"

        frame = pd.read_csv(csv_path)

        assert len(frame) == count

        assert len(frame.columns) == 101

        with np.load(
            sequence_path,
            allow_pickle=False,
        ) as sequences:
            np.testing.assert_array_equal(
                frame["match_id"].to_numpy(),
                sequences["match_ids"],
            )

            np.testing.assert_array_equal(
                frame["target"].to_numpy(),
                sequences["target"],
            )

            expected_shape = (
                count,
                SEQUENCE_LENGTH,
                len(SEQUENCE_COLUMNS),
            )

            assert sequences["home_sequences"].shape == expected_shape

            assert sequences["away_sequences"].shape == expected_shape

            assert sequences["home_masks"].shape == (
                count,
                SEQUENCE_LENGTH,
            )

            assert sequences["away_masks"].shape == (
                count,
                SEQUENCE_LENGTH,
            )

    assert report["feature_count"] == len(FEATURE_COLUMNS)

    assert report["matches"] == 6

    assert report["splits"]["train"]["matches"] == 4

    saved_report = json.loads(audit_path.read_text(encoding="utf-8"))

    assert saved_report == report
