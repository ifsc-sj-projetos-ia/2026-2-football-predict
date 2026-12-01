"""Testes dos indicadores históricos e da prevenção de vazamento."""

import numpy as np
import pandas as pd
import pytest

from football_predict.config import (
    ELO_HOME_ADVANTAGE,
    ELO_INITIAL_RATING,
    ELO_K_FACTOR,
    SEQUENCE_LENGTH,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    SEQUENCE_COLUMNS,
    HistoricalMatch,
    build_features,
    build_sequence,
    calculate_points,
    summarize_history,
    update_elo,
)


@pytest.mark.parametrize(
    ("goals_for", "goals_against", "expected"),
    [
        (2, 0, 3),
        (1, 1, 1),
        (0, 2, 0),
    ],
)
def test_calculate_points(
    goals_for,
    goals_against,
    expected,
):
    assert (
        calculate_points(
            goals_for,
            goals_against,
        )
        == expected
    )


def test_empty_history():
    summary = summarize_history(
        [],
        window=5,
    )

    assert summary["matches"] == 0

    assert all(value == 0 for value in summary.values())


def test_summarize_history():
    history = [
        HistoricalMatch(2, 0, 3, 1),
        HistoricalMatch(1, 1, 1, 0),
        HistoricalMatch(0, 2, 0, 1),
    ]

    summary = summarize_history(
        history,
        window=3,
    )

    assert summary["matches"] == 3

    assert summary["avg_goals_for"] == pytest.approx(1.0)

    assert summary["avg_goals_against"] == pytest.approx(1.0)

    assert summary["win_rate"] == pytest.approx(1 / 3)

    assert summary["draw_rate"] == pytest.approx(1 / 3)

    assert summary["loss_rate"] == pytest.approx(1 / 3)

    assert summary["points_rate"] == pytest.approx(4 / 9)


def test_rolling_window_uses_most_recent_matches():
    history = [
        HistoricalMatch(5, 0, 3, 1),
        HistoricalMatch(2, 1, 3, 0),
        HistoricalMatch(0, 1, 0, 1),
    ]

    summary = summarize_history(
        history,
        window=2,
    )

    assert summary["matches"] == 2

    assert summary["avg_goals_for"] == pytest.approx(1.0)

    assert summary["avg_goals_against"] == pytest.approx(1.0)

    assert summary["points_rate"] == pytest.approx(0.5)


def test_elo_update():
    home, away = update_elo(
        ELO_INITIAL_RATING,
        ELO_INITIAL_RATING,
        home_goals=2,
        away_goals=0,
    )

    expected_home_probability = 1 / (1 + 10 ** (-ELO_HOME_ADVANTAGE / 400))

    expected_adjustment = ELO_K_FACTOR * (1 - expected_home_probability)

    assert home == pytest.approx(ELO_INITIAL_RATING + expected_adjustment)

    assert away == pytest.approx(ELO_INITIAL_RATING - expected_adjustment)

    assert home + away == pytest.approx(ELO_INITIAL_RATING * 2)


def test_build_empty_sequence():
    sequence, mask = build_sequence([])

    assert sequence.shape == (
        SEQUENCE_LENGTH,
        len(SEQUENCE_COLUMNS),
    )

    assert mask.shape == (SEQUENCE_LENGTH,)

    assert not mask.any()

    assert np.all(sequence == 0)


def test_build_sequence_with_padding():
    history = [
        HistoricalMatch(2, 0, 3, 1),
        HistoricalMatch(1, 1, 1, 0),
    ]

    sequence, mask = build_sequence(history)

    assert mask.sum() == 2

    assert mask[:2].all()

    assert not mask[2:].any()

    np.testing.assert_array_equal(
        sequence[0],
        [2, 0, 3, 1],
    )

    np.testing.assert_array_equal(
        sequence[1],
        [1, 1, 1, 0],
    )

    assert np.all(sequence[2:] == 0)


def test_build_sequence_respects_maximum_length():
    history = [
        HistoricalMatch(
            goals_for=index,
            goals_against=0,
            points=3,
            is_home=1,
        )
        for index in range(SEQUENCE_LENGTH + 2)
    ]

    sequence, mask = build_sequence(history)

    assert mask.all()

    assert sequence[0, 0] == 2

    assert sequence[-1, 0] == SEQUENCE_LENGTH + 1


def test_feature_contract(historical_matches):
    result = build_features(historical_matches)

    assert len(FEATURE_COLUMNS) == 95

    assert len(set(FEATURE_COLUMNS)) == 95

    assert result.frame.shape == (6, 101)

    assert "target" not in FEATURE_COLUMNS

    assert "result" not in FEATURE_COLUMNS

    assert "home_goals" not in FEATURE_COLUMNS

    assert "away_goals" not in FEATURE_COLUMNS

    assert np.isfinite(
        result.frame.loc[
            :,
            list(FEATURE_COLUMNS),
        ].to_numpy(dtype=float)
    ).all()


def test_first_match_has_no_previous_history(
    historical_matches,
):
    result = build_features(historical_matches)

    first = result.frame.iloc[0]

    assert first["home_history_matches"] == 0

    assert first["away_history_matches"] == 0

    assert first["home_last_5_matches"] == 0

    assert first["away_last_5_matches"] == 0

    assert first["home_elo"] == ELO_INITIAL_RATING

    assert first["away_elo"] == ELO_INITIAL_RATING

    assert first["home_season_position"] == 1

    assert first["away_season_position"] == 1

    assert not result.home_masks[0].any()

    assert not result.away_masks[0].any()


def test_previous_matches_are_used(historical_matches):
    result = build_features(historical_matches)

    row = result.frame.set_index("match_id").loc[3]

    assert row["home_history_matches"] == 1

    assert row["home_last_5_avg_goals_for"] == 0

    assert row["home_last_5_avg_goals_against"] == 2

    assert row["home_last_5_loss_rate"] == 1

    assert row["home_days_since_last_match"] == 7


def test_venue_history(historical_matches):
    result = build_features(historical_matches)

    row = result.frame.set_index("match_id").loc[4]

    assert row["home_venue_last_5_matches"] == 1

    assert row["home_venue_last_5_win_rate"] == 1

    assert row["away_venue_last_5_matches"] == 1

    assert row["away_venue_last_5_win_rate"] == 1


def test_head_to_head_history(historical_matches):
    result = build_features(historical_matches)

    row = result.frame.set_index("match_id").loc[5]

    assert row["home_h2h_last_5_matches"] == 1

    assert row["home_h2h_last_5_win_rate"] == 1

    assert row["away_h2h_last_5_matches"] == 1

    assert row["away_h2h_last_5_loss_rate"] == 1


def test_standings_use_previous_matches(
    historical_matches,
):
    result = build_features(historical_matches)

    row = result.frame.set_index("match_id").loc[3]

    assert row["home_season_matches"] == 1

    assert row["home_season_points"] == 0

    assert row["home_season_position"] == 4

    assert row["away_season_position"] == 3


def test_new_season_resets_standings(
    historical_matches,
):
    result = build_features(historical_matches)

    row = result.frame.set_index("match_id").loc[5]

    assert row["home_season_matches"] == 0

    assert row["home_season_points"] == 0

    assert row["home_season_position"] == 1

    assert row["home_history_matches"] == 2

    assert row["home_elo"] != ELO_INITIAL_RATING


def test_current_and_future_results_do_not_change_features(
    historical_matches,
):
    original = build_features(historical_matches)

    modified = historical_matches.copy()

    modified.loc[
        modified["match_id"] == 6,
        ["home_goals", "away_goals", "result", "target"],
    ] = [4, 0, "H", 0]

    updated = build_features(modified)

    pd.testing.assert_frame_equal(
        original.frame.loc[:, list(FEATURE_COLUMNS)],
        updated.frame.loc[:, list(FEATURE_COLUMNS)],
    )

    np.testing.assert_array_equal(
        original.home_sequences,
        updated.home_sequences,
    )

    np.testing.assert_array_equal(
        original.away_sequences,
        updated.away_sequences,
    )

    assert original.frame.iloc[-1]["target"] != updated.frame.iloc[-1]["target"]


def test_same_day_results_do_not_change_features(
    historical_matches,
):
    original = build_features(historical_matches)

    modified = historical_matches.copy()

    modified.loc[
        modified["match_id"] == 1,
        ["home_goals", "away_goals", "result", "target"],
    ] = [0, 3, "A", 2]

    updated = build_features(modified)

    columns = list(FEATURE_COLUMNS)

    pd.testing.assert_frame_equal(
        original.frame.iloc[:2][columns],
        updated.frame.iloc[:2][columns],
    )

    np.testing.assert_array_equal(
        original.home_sequences[:2],
        updated.home_sequences[:2],
    )

    np.testing.assert_array_equal(
        original.away_sequences[:2],
        updated.away_sequences[:2],
    )

    assert original.frame.iloc[2]["home_elo"] != updated.frame.iloc[2]["home_elo"]


def test_shuffled_input_produces_same_features(
    historical_matches,
):
    original = build_features(historical_matches)

    shuffled = historical_matches.iloc[::-1]

    updated = build_features(shuffled)

    pd.testing.assert_frame_equal(
        original.frame,
        updated.frame,
    )

    np.testing.assert_array_equal(
        original.home_sequences,
        updated.home_sequences,
    )

    np.testing.assert_array_equal(
        original.away_sequences,
        updated.away_sequences,
    )


def test_reject_inconsistent_target(historical_matches):
    historical_matches.loc[0, "target"] = 2

    with pytest.raises(
        ValueError,
        match="classes incompatíveis",
    ):
        build_features(historical_matches)


def test_reject_duplicate_match_id(historical_matches):
    historical_matches.loc[1, "match_id"] = 1

    with pytest.raises(
        ValueError,
        match="identificadores duplicados",
    ):
        build_features(historical_matches)


def test_reject_multiple_matches_for_team_on_same_day(
    historical_matches,
):
    historical_matches.loc[2, "date"] = "2019-04-01"

    with pytest.raises(
        ValueError,
        match="mesma data",
    ):
        build_features(historical_matches)


def test_reject_empty_dataset(historical_matches):
    with pytest.raises(
        ValueError,
        match="vazio",
    ):
        build_features(historical_matches.iloc[:0])
