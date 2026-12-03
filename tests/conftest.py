"""Fixtures compartilhadas pelos testes do projeto."""

import numpy as np
import pandas as pd
import pytest

from football_predict.feature_engineering import FEATURE_COLUMNS


@pytest.fixture
def historical_matches():
    """Partidas artificiais para testar a engenharia de características."""

    rows = [
        (
            1,
            2019,
            "2019-04-01",
            "Time A",
            "Time B",
            2,
            0,
            "H",
            0,
        ),
        (
            2,
            2019,
            "2019-04-01",
            "Time C",
            "Time D",
            0,
            1,
            "A",
            2,
        ),
        (
            3,
            2019,
            "2019-04-08",
            "Time B",
            "Time C",
            1,
            1,
            "D",
            1,
        ),
        (
            4,
            2019,
            "2019-04-15",
            "Time A",
            "Time D",
            0,
            1,
            "A",
            2,
        ),
        (
            5,
            2020,
            "2020-08-01",
            "Time A",
            "Time B",
            1,
            0,
            "H",
            0,
        ),
        (
            6,
            2023,
            "2023-04-15",
            "Time B",
            "Time A",
            1,
            1,
            "D",
            1,
        ),
    ]

    return pd.DataFrame(
        rows,
        columns=[
            "match_id",
            "season",
            "date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "result",
            "target",
        ],
    )


@pytest.fixture
def model_features_dir(tmp_path):
    """Gera dados tabulares artificiais de treinamento e validação."""

    rng = np.random.default_rng(42)

    destination = tmp_path / "features"

    destination.mkdir()

    configurations = (
        ("train", 2019, 1, 15),
        ("validation", 2020, 1001, 3),
    )

    for name, season, first_id, repetitions in configurations:
        targets = np.tile(
            [0, 0, 1, 2],
            repetitions,
        )

        size = len(targets)

        values = rng.normal(size=(size, len(FEATURE_COLUMNS)))

        values[:, 0] += targets * 2

        metadata = pd.DataFrame(
            {
                "match_id": np.arange(
                    first_id,
                    first_id + size,
                ),
                "season": season,
                "date": pd.date_range(
                    start=f"{season}-04-01",
                    periods=size,
                    freq="D",
                ).strftime("%Y-%m-%d"),
                "home_team": "Time A",
                "away_team": "Time B",
            }
        )

        features = pd.DataFrame(
            values,
            columns=list(FEATURE_COLUMNS),
        )

        frame = pd.concat(
            [metadata, features],
            axis=1,
        )

        frame["target"] = targets

        frame.to_csv(
            destination / f"{name}_features.csv",
            index=False,
        )

    return destination
