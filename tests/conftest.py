"""Fixtures compartilhadas pelos testes do projeto."""

import pandas as pd
import pytest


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
