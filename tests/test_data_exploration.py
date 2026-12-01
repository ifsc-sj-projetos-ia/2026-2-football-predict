"""Testes da análise exploratória dos dados."""

import json

import pandas as pd
import pytest

from football_predict.data_exploration import (
    build_training_summary,
    calculate_mean_goals,
    calculate_result_percentages,
    calculate_team_frequency,
    generate_eda_reports,
    select_training_matches,
)


@pytest.fixture
def sample_matches():
    return pd.DataFrame(
        {
            "season": [2019, 2019, 2020, 2025],
            "home_team": [
                "Flamengo",
                "Palmeiras",
                "Corinthians",
                "Santos",
            ],
            "away_team": [
                "Palmeiras",
                "Flamengo",
                "São Paulo",
                "Corinthians",
            ],
            "home_goals": [2, 1, 3, 4],
            "away_goals": [0, 1, 1, 0],
            "target": [0, 1, 0, 0],
        }
    )


def test_select_training_matches(sample_matches):
    train = select_training_matches(sample_matches)

    assert len(train) == 2
    assert train["season"].max() == 2019


def test_reject_empty_training_data(sample_matches):
    future_matches = sample_matches.loc[sample_matches["season"] >= 2020]

    with pytest.raises(
        ValueError,
        match="período de treinamento",
    ):
        select_training_matches(future_matches)


def test_training_summary(sample_matches):
    summary = build_training_summary(sample_matches)

    assert summary["matches"] == 2
    assert summary["unique_teams"] == 2
    assert summary["total_goals"] == 4
    assert summary["mean_goals_per_match"] == 2.0

    assert summary["class_distribution"]["0"]["count"] == 1
    assert summary["class_distribution"]["1"]["count"] == 1
    assert summary["class_distribution"]["2"]["count"] == 0

    assert "matches_per_season" not in summary


def test_calculate_result_percentages(sample_matches):
    train = select_training_matches(sample_matches)

    percentages = calculate_result_percentages(train)

    assert percentages.loc[2019, 0] == pytest.approx(50.0)
    assert percentages.loc[2019, 1] == pytest.approx(50.0)
    assert percentages.loc[2019, 2] == pytest.approx(0.0)


def test_result_percentages_sum_to_one_hundred(sample_matches):
    train = select_training_matches(sample_matches)

    percentages = calculate_result_percentages(train)

    for total in percentages.sum(axis=1):
        assert total == pytest.approx(100.0)


def test_calculate_mean_goals(sample_matches):
    train = select_training_matches(sample_matches)

    means = calculate_mean_goals(train)

    assert means.loc[2019, "home_goals"] == pytest.approx(1.5)
    assert means.loc[2019, "away_goals"] == pytest.approx(0.5)


def test_calculate_team_frequency(sample_matches):
    train = select_training_matches(sample_matches)

    frequency = calculate_team_frequency(train)

    assert frequency["Flamengo"] == 2
    assert frequency["Palmeiras"] == 2

    assert frequency.sum() == len(train) * 2


def test_training_summary_ignores_future_matches(sample_matches):
    original = build_training_summary(sample_matches)

    modified = sample_matches.copy()

    modified.loc[
        modified["season"] >= 2020,
        "home_goals",
    ] = 100

    modified.loc[
        modified["season"] >= 2020,
        "target",
    ] = 2

    updated = build_training_summary(modified)

    assert original == updated


def test_generate_eda_reports(
    tmp_path,
    sample_matches,
):
    destination = tmp_path / "eda"

    summary = generate_eda_reports(
        sample_matches,
        report_dir=destination,
    )

    expected_files = {
        "class_distribution.png",
        "result_distribution_by_season.png",
        "goals_distribution.png",
        "mean_goals_by_season.png",
        "team_frequency.png",
        "summary.json",
    }

    generated_files = {file.name for file in destination.iterdir()}

    assert generated_files == expected_files

    for filename in expected_files:
        file = destination / filename

        assert file.is_file()
        assert file.stat().st_size > 0

    saved_summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))

    assert saved_summary == summary
