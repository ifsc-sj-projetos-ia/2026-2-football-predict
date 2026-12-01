"""Testes da limpeza e validação das partidas."""

import pandas as pd
import pytest

from football_predict.config import (
    AWAY_WIN,
    DRAW,
    FIRST_SEASON,
    HOME_WIN,
    LAST_SEASON,
    TRAIN_END_SEASON,
    VALIDATION_END_SEASON,
)
from football_predict.data_preprocessing import (
    CLEAN_COLUMNS,
    clean_matches,
    validate_season_coverage,
)


@pytest.fixture
def sample_matches():
    return pd.DataFrame(
        [
            {
                "id_match": 1,
                "season": 2019,
                "date": "2019-04-27",
                "home": "Flamengo",
                "score": "2x0",
                "away": "Palmeiras",
            },
            {
                "id_match": 2,
                "season": 2019,
                "date": "2019-05-04",
                "home": "Palmeiras",
                "score": "1x1",
                "away": "Corinthians",
            },
            {
                "id_match": 3,
                "season": 2019,
                "date": "2019-05-11",
                "home": "Corinthians",
                "score": "0x2",
                "away": "Flamengo",
            },
        ]
    )


def test_clean_columns(sample_matches):
    clean, _ = clean_matches(sample_matches)

    assert list(clean.columns) == list(CLEAN_COLUMNS)


def test_target_mapping(sample_matches):
    clean, _ = clean_matches(sample_matches)

    assert clean["target"].tolist() == [
        HOME_WIN,
        DRAW,
        AWAY_WIN,
    ]

    assert clean["result"].tolist() == [
        "H",
        "D",
        "A",
    ]


def test_score_conversion(sample_matches):
    clean, _ = clean_matches(sample_matches)

    assert clean["home_goals"].tolist() == [2, 1, 0]
    assert clean["away_goals"].tolist() == [0, 1, 2]


def test_matches_are_sorted_chronologically(sample_matches):
    shuffled = sample_matches.iloc[::-1]

    clean, _ = clean_matches(shuffled)

    assert clean["date"].is_monotonic_increasing

    assert clean["match_id"].tolist() == [
        1,
        2,
        3,
    ]


def test_duplicate_removal(sample_matches):
    duplicate = sample_matches.iloc[[0]].copy()

    duplicate["id_match"] = 99

    raw = pd.concat(
        [sample_matches, duplicate],
        ignore_index=True,
    )

    clean, report = clean_matches(raw)

    assert len(clean) == 3
    assert report["duplicates_removed"] == 1
    assert report["removed_match_ids"] == [99]
    assert report["clean_records"] == 3


def test_filter_outside_period(sample_matches):
    additional = sample_matches.iloc[[0]].copy()

    additional["id_match"] = 99
    additional["season"] = LAST_SEASON + 1
    additional["date"] = "2026-04-01"
    additional["score"] = "x"

    raw = pd.concat(
        [sample_matches, additional],
        ignore_index=True,
    )

    clean, report = clean_matches(raw)

    assert len(clean) == 3
    assert report["records_outside_period"] == 1


def test_missing_required_column(sample_matches):
    raw = sample_matches.drop(columns=["score"])

    with pytest.raises(
        ValueError,
        match="Colunas obrigatórias",
    ):
        clean_matches(raw)


@pytest.mark.parametrize(
    "invalid_score",
    [
        "",
        None,
        "x",
        "abc",
        "-1x2",
        "2.5x1",
    ],
)
def test_invalid_scores(
    sample_matches,
    invalid_score,
):
    sample_matches.loc[0, "score"] = invalid_score

    with pytest.raises(
        ValueError,
        match="placares inválidos",
    ):
        clean_matches(sample_matches)


def test_invalid_date(sample_matches):
    sample_matches.loc[0, "date"] = "invalid"

    with pytest.raises(ValueError):
        clean_matches(sample_matches)


def test_missing_date(sample_matches):
    sample_matches.loc[0, "date"] = None

    with pytest.raises(
        ValueError,
        match="datas ausentes",
    ):
        clean_matches(sample_matches)


def test_missing_team(sample_matches):
    sample_matches.loc[0, "home"] = None

    with pytest.raises(
        ValueError,
        match="nomes de equipes inválidos",
    ):
        clean_matches(sample_matches)


def test_team_cannot_play_against_itself(sample_matches):
    sample_matches.loc[0, "away"] = "Flamengo"

    with pytest.raises(
        ValueError,
        match="enfrentar a si mesma",
    ):
        clean_matches(sample_matches)


def test_normalize_team_names(sample_matches):
    sample_matches.loc[0, "home"] = "  Flamengo  "

    clean, _ = clean_matches(sample_matches)

    assert clean.loc[0, "home_team"] == "Flamengo"


def test_conflicting_duplicates(sample_matches):
    conflicting = sample_matches.iloc[[0]].copy()

    conflicting["id_match"] = 99
    conflicting["score"] = "3x0"

    raw = pd.concat(
        [sample_matches, conflicting],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="informações conflitantes",
    ):
        clean_matches(raw)


def test_conflicting_match_ids(sample_matches):
    sample_matches.loc[1, "id_match"] = 1

    with pytest.raises(
        ValueError,
        match="identificadores de partidas conflitantes",
    ):
        clean_matches(sample_matches)


def test_team_cannot_play_twice_on_same_date(sample_matches):
    sample_matches.loc[1, "date"] = "2019-04-27"

    with pytest.raises(
        ValueError,
        match="mesma data",
    ):
        clean_matches(sample_matches)


def test_cross_year_season_is_valid(sample_matches):
    sample_matches.loc[0, "season"] = 2020
    sample_matches.loc[0, "date"] = "2021-01-26"

    clean, _ = clean_matches(sample_matches)

    match = clean.loc[clean["match_id"] == 1].iloc[0]

    assert match["season"] == 2020
    assert match["date"].year == 2021


def test_no_missing_values(sample_matches):
    clean, report = clean_matches(sample_matches)

    assert not clean.isna().any().any()
    assert report["missing_values"] == 0


def test_season_coverage_rejects_incomplete_data(
    sample_matches,
):
    clean, _ = clean_matches(sample_matches)

    with pytest.raises(
        ValueError,
        match="Cobertura inesperada",
    ):
        validate_season_coverage(clean)


def test_chronological_limits():
    assert FIRST_SEASON <= TRAIN_END_SEASON < VALIDATION_END_SEASON < LAST_SEASON
