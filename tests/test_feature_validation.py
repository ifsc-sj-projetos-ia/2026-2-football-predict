"""Testes adicionais de validação e prevenção de vazamento temporal."""

import numpy as np
import pandas as pd
import pytest

from football_predict.config import (
    FIRST_SEASON,
    LAST_SEASON,
)
from football_predict.feature_dataset import (
    export_feature_datasets,
    split_indices,
    validate_feature_data,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    build_features,
    validate_matches,
)

# ============================================================
# Validação das partidas utilizadas na engenharia de dados
# ============================================================


def test_reject_missing_required_column(
    historical_matches,
):
    frame = historical_matches.drop(columns=["home_goals"])

    with pytest.raises(
        ValueError,
        match="Colunas obrigatórias ausentes",
    ):
        validate_matches(frame)


def test_reject_missing_values(
    historical_matches,
):
    frame = historical_matches.copy()

    frame.loc[0, "home_team"] = None

    with pytest.raises(
        ValueError,
        match="valores ausentes",
    ):
        validate_matches(frame)


def test_reject_empty_date(
    historical_matches,
):
    frame = historical_matches.copy()

    frame.loc[0, "date"] = ""

    with pytest.raises(
        ValueError,
        match="datas inválidas",
    ):
        validate_matches(frame)


@pytest.mark.parametrize(
    "invalid_season",
    [
        FIRST_SEASON - 1,
        LAST_SEASON + 1,
    ],
)
def test_reject_season_outside_period(
    historical_matches,
    invalid_season,
):
    frame = historical_matches.copy()

    frame.loc[0, "season"] = invalid_season

    with pytest.raises(
        ValueError,
        match="temporadas fora do período",
    ):
        validate_matches(frame)


@pytest.mark.parametrize(
    "invalid_id",
    [0, -1],
)
def test_reject_invalid_match_id(
    historical_matches,
    invalid_id,
):
    frame = historical_matches.copy()

    frame.loc[0, "match_id"] = invalid_id

    with pytest.raises(
        ValueError,
        match="identificadores inválidos",
    ):
        validate_matches(frame)


@pytest.mark.parametrize(
    "column",
    [
        "home_goals",
        "away_goals",
    ],
)
def test_reject_negative_goals(
    historical_matches,
    column,
):
    frame = historical_matches.copy()

    frame.loc[0, column] = -1

    with pytest.raises(
        ValueError,
        match="placares negativos",
    ):
        validate_matches(frame)


@pytest.mark.parametrize(
    "column",
    [
        "home_team",
        "away_team",
    ],
)
def test_reject_blank_team_name(
    historical_matches,
    column,
):
    frame = historical_matches.copy()

    frame.loc[0, column] = "   "

    with pytest.raises(
        ValueError,
        match="nomes de equipes inválidos",
    ):
        validate_matches(frame)


def test_reject_team_playing_against_itself(
    historical_matches,
):
    frame = historical_matches.copy()

    frame.loc[0, "away_team"] = frame.loc[0, "home_team"]

    with pytest.raises(
        ValueError,
        match="enfrentar a si mesma",
    ):
        validate_matches(frame)


def test_reject_duplicate_fixture(
    historical_matches,
):
    duplicate = historical_matches.iloc[[0]].copy()

    duplicate["match_id"] = 99

    duplicate["date"] = "2019-04-22"

    frame = pd.concat(
        [
            historical_matches,
            duplicate,
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="confrontos duplicados",
    ):
        validate_matches(frame)


@pytest.mark.parametrize(
    "invalid_result",
    ["D", "A", "X"],
)
def test_reject_inconsistent_result(
    historical_matches,
    invalid_result,
):
    frame = historical_matches.copy()

    frame.loc[0, "result"] = invalid_result

    with pytest.raises(
        ValueError,
        match="resultados incompatíveis",
    ):
        validate_matches(frame)


# ============================================================
# Validação da divisão cronológica dos datasets
# ============================================================


def test_reject_matches_outside_defined_splits(
    historical_matches,
):
    data = build_features(historical_matches)

    additional = data.frame.iloc[[-1]].copy()

    additional["match_id"] = 99

    additional["season"] = LAST_SEASON + 1

    frame = pd.concat(
        [
            data.frame,
            additional,
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="fora dos conjuntos definidos",
    ):
        split_indices(frame)


@pytest.mark.parametrize(
    ("match_id", "new_date"),
    [
        (4, "2020-12-31"),
        (5, "2023-12-31"),
    ],
)
def test_reject_overlapping_dataset_periods(
    historical_matches,
    match_id,
    new_date,
):
    data = build_features(historical_matches)

    frame = data.frame.copy()

    frame.loc[
        frame["match_id"] == match_id,
        "date",
    ] = pd.Timestamp(new_date)

    with pytest.raises(
        ValueError,
        match="ordem cronológica",
    ):
        split_indices(frame)


@pytest.mark.parametrize(
    ("removed_season", "expected_message"),
    [
        (2019, "train está vazio"),
        (2023, "test está vazio"),
    ],
)
def test_reject_missing_dataset_partition(
    historical_matches,
    removed_season,
    expected_message,
):
    data = build_features(historical_matches)

    frame = data.frame.loc[data.frame["season"] != removed_season]

    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        split_indices(frame)


# ============================================================
# Validação do contrato das características
# ============================================================


def test_reject_incompatible_feature_columns(
    historical_matches,
):
    data = build_features(historical_matches)

    data.frame = data.frame.drop(columns=["home_elo"])

    with pytest.raises(
        ValueError,
        match="contrato de características",
    ):
        validate_feature_data(data)


def test_reject_duplicate_feature_match_ids(
    historical_matches,
):
    data = build_features(historical_matches)

    data.frame.loc[1, "match_id"] = data.frame.loc[0, "match_id"]

    with pytest.raises(
        ValueError,
        match="identificadores duplicados",
    ):
        validate_feature_data(data)


def test_reject_unsorted_feature_dates(
    historical_matches,
):
    data = build_features(historical_matches)

    data.frame.loc[0, "date"] = data.frame["date"].max() + pd.Timedelta(days=1)

    with pytest.raises(
        ValueError,
        match="ordenadas cronologicamente",
    ):
        validate_feature_data(data)


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_reject_non_finite_tabular_features(
    historical_matches,
    invalid_value,
):
    data = build_features(historical_matches)

    data.frame.loc[0, "home_elo"] = invalid_value

    with pytest.raises(
        ValueError,
        match="características tabulares inválidas",
    ):
        validate_feature_data(data)


@pytest.mark.parametrize(
    ("side", "invalid_value"),
    [
        ("home", np.nan),
        ("home", np.inf),
        ("away", np.nan),
        ("away", -np.inf),
    ],
)
def test_reject_non_finite_sequences(
    historical_matches,
    side,
    invalid_value,
):
    data = build_features(historical_matches)

    sequences = getattr(
        data,
        f"{side}_sequences",
    )

    sequences[0, 0, 0] = invalid_value

    with pytest.raises(
        ValueError,
        match="valores inválidos nas sequências",
    ):
        validate_feature_data(data)


@pytest.mark.parametrize(
    "side",
    [
        "home",
        "away",
    ],
)
def test_reject_non_boolean_masks(
    historical_matches,
    side,
):
    data = build_features(historical_matches)

    attribute = f"{side}_masks"

    masks = getattr(
        data,
        attribute,
    )

    setattr(
        data,
        attribute,
        masks.astype(np.int64),
    )

    with pytest.raises(
        ValueError,
        match="valores booleanos",
    ):
        validate_feature_data(data)


def test_reject_invalid_away_sequence_padding(
    historical_matches,
):
    data = build_features(historical_matches)

    assert not data.away_masks[0, 0]

    data.away_sequences[0, 0, 0] = 5

    with pytest.raises(
        ValueError,
        match="preenchimento das sequências do visitante",
    ):
        validate_feature_data(data)


def test_reject_invalid_away_mask_with_gaps(
    historical_matches,
):
    data = build_features(historical_matches)

    data.away_masks[0, 2] = True

    with pytest.raises(
        ValueError,
        match="preenchimento à direita",
    ):
        validate_feature_data(data)


def test_export_rejects_invalid_data_without_creating_files(
    historical_matches,
    tmp_path,
):
    data = build_features(historical_matches)

    data.frame.loc[0, "home_elo"] = np.inf

    destination = tmp_path / "features"

    audit_path = tmp_path / "features_audit.json"

    with pytest.raises(
        ValueError,
        match="características tabulares inválidas",
    ):
        export_feature_datasets(
            data,
            destination=destination,
            audit_path=audit_path,
        )

    assert not destination.exists()

    assert not audit_path.exists()


# ============================================================
# Prevenção de vazamento temporal
# ============================================================


def test_intermediate_result_does_not_affect_previous_features(
    historical_matches,
):
    """Alterar um resultado não pode modificar previsões anteriores."""

    original = build_features(historical_matches)

    modified = historical_matches.copy()

    changed_match_id = 3

    modified.loc[
        modified["match_id"] == changed_match_id,
        [
            "home_goals",
            "away_goals",
            "result",
            "target",
        ],
    ] = [3, 0, "H", 0]

    updated = build_features(modified)

    changed_date = original.frame.loc[
        original.frame["match_id"] == changed_match_id,
        "date",
    ].iloc[0]

    previous_or_current = original.frame["date"] <= changed_date

    indices = np.flatnonzero(previous_or_current.to_numpy())

    columns = list(FEATURE_COLUMNS)

    pd.testing.assert_frame_equal(
        original.frame.loc[
            previous_or_current,
            columns,
        ],
        updated.frame.loc[
            previous_or_current,
            columns,
        ],
    )

    np.testing.assert_array_equal(
        original.home_sequences[indices],
        updated.home_sequences[indices],
    )

    np.testing.assert_array_equal(
        original.away_sequences[indices],
        updated.away_sequences[indices],
    )

    np.testing.assert_array_equal(
        original.home_masks[indices],
        updated.home_masks[indices],
    )

    np.testing.assert_array_equal(
        original.away_masks[indices],
        updated.away_masks[indices],
    )

    original_rows = original.frame.set_index("match_id")

    updated_rows = updated.frame.set_index("match_id")

    assert (
        original_rows.loc[changed_match_id, "target"]
        != updated_rows.loc[changed_match_id, "target"]
    )

    # O Time B participa da partida 5 como visitante.
    # Seu Elo deve refletir a alteração histórica.
    assert original_rows.loc[5, "away_elo"] != updated_rows.loc[5, "away_elo"]


def test_future_seasons_do_not_affect_training_features(
    historical_matches,
):
    """Resultados de validação e teste não alteram o treinamento."""

    original = build_features(historical_matches)

    modified = historical_matches.copy()

    modified.loc[
        modified["season"] >= 2020,
        [
            "home_goals",
            "away_goals",
            "result",
            "target",
        ],
    ] = [5, 0, "H", 0]

    updated = build_features(modified)

    train_indices = split_indices(original.frame)["train"]

    pd.testing.assert_frame_equal(
        original.frame.iloc[train_indices],
        updated.frame.iloc[train_indices],
    )

    for side in ("home", "away"):
        original_sequences = getattr(
            original,
            f"{side}_sequences",
        )

        updated_sequences = getattr(
            updated,
            f"{side}_sequences",
        )

        np.testing.assert_array_equal(
            original_sequences[train_indices],
            updated_sequences[train_indices],
        )

        original_masks = getattr(
            original,
            f"{side}_masks",
        )

        updated_masks = getattr(
            updated,
            f"{side}_masks",
        )

        np.testing.assert_array_equal(
            original_masks[train_indices],
            updated_masks[train_indices],
        )
