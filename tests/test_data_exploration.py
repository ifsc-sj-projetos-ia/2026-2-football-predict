"""Testes da análise exploratória dos dados."""

import json

import pandas as pd
import pytest

from football_predict.data_exploration import (
    build_training_summary,
    generate_eda_reports,
    select_training_matches,
)


@pytest.fixture
def sample_matches():
    return pd.DataFrame(
        {
            "season": [
                2019,
                2019,
                2020,
                2025,
            ],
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
            "home_goals": [
                2,
                1,
                3,
                4,
            ],
            "away_goals": [
                0,
                1,
                1,
                0,
            ],
            "target": [
                0,
                1,
                0,
                0,
            ],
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


def test_generate_eda_reports(
    tmp_path,
    sample_matches,
):
    destination = tmp_path / "eda"

    summary = generate_eda_reports(
        sample_matches,
        report_dir=destination,
    )

    expected_files = [
        "class_distribution.png",
        "matches_per_season.png",
        "goals_distribution.png",
        "summary.json",
    ]

    for filename in expected_files:
        file = destination / filename

        assert file.is_file()
        assert file.stat().st_size > 0

    saved_summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))

    assert saved_summary == summary
