"""Construção de características para previsões individuais."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from football_predict.config import (
    CLEAN_MATCHES_PATH,
    LAST_SEASON,
    VALIDATION_END_SEASON,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    FeatureBuilder,
    build_season_rosters,
    validate_matches,
)


@dataclass
class PredictionTable:
    """Características tabulares sem variável alvo."""

    X: pd.DataFrame


@dataclass
class MatchSnapshot:
    """Informações conhecidas antes de um confronto."""

    season: int
    date: pd.Timestamp
    home_team: str
    away_team: str
    tabular: PredictionTable
    home_sequences: np.ndarray
    away_sequences: np.ndarray
    home_masks: np.ndarray
    away_masks: np.ndarray
    home_history: pd.DataFrame
    away_history: pd.DataFrame
    head_to_head: pd.DataFrame
    actual_score: tuple[int, int] | None

    def inputs_for(self, model_name: str) -> dict[str, np.ndarray]:
        """Seleciona as entradas necessárias para cada rede neural."""

        tabular = {
            "tabular": self.tabular.X.to_numpy(dtype=np.float32),
        }

        sequential = {
            "home_sequence": self.home_sequences,
            "away_sequence": self.away_sequences,
            "home_mask": self.home_masks,
            "away_mask": self.away_masks,
        }

        if model_name == "mlp":
            return tabular

        if model_name == "lstm":
            return sequential

        if model_name == "hybrid_lstm":
            return {**tabular, **sequential}

        raise ValueError(f"Arquitetura desconhecida: {model_name}")


def load_history(
    path: Path = CLEAN_MATCHES_PATH,
) -> pd.DataFrame:
    """Carrega e valida o histórico esportivo."""

    return validate_matches(pd.read_csv(path))


def available_seasons(matches: pd.DataFrame) -> list[int]:
    """Retorna somente as temporadas destinadas ao teste."""

    return sorted(
        int(season)
        for season in matches["season"].unique()
        if VALIDATION_END_SEASON < season <= LAST_SEASON
    )


def season_teams(
    matches: pd.DataFrame,
    season: int,
) -> list[str]:
    """Retorna os participantes de uma temporada."""

    frame = matches.loc[matches["season"] == season]

    teams = set(frame["home_team"]) | set(frame["away_team"])

    return sorted(teams)


def recent_matches(
    history: pd.DataFrame,
    team: str,
    limit: int = 5,
) -> pd.DataFrame:
    """Obtém as últimas partidas de uma equipe."""

    selected = history.loc[history["home_team"].eq(team) | history["away_team"].eq(team)]

    return (
        selected.sort_values(
            ["date", "match_id"],
            ascending=False,
        )
        .head(limit)
        .reset_index(drop=True)
    )


def recent_head_to_head(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    limit: int = 5,
) -> pd.DataFrame:
    """Obtém os confrontos anteriores entre duas equipes."""

    direct = history["home_team"].eq(home_team) & history["away_team"].eq(away_team)

    reverse = history["home_team"].eq(away_team) & history["away_team"].eq(home_team)

    return (
        history.loc[direct | reverse]
        .sort_values(
            ["date", "match_id"],
            ascending=False,
        )
        .head(limit)
        .reset_index(drop=True)
    )


def build_match_snapshot(
    matches: pd.DataFrame,
    season: int,
    date,
    home_team: str,
    away_team: str,
) -> MatchSnapshot:
    """Reconstrói o estado das equipes antes da data informada."""

    frame = validate_matches(matches)

    reference_date = pd.Timestamp(date).normalize()

    if pd.isna(reference_date):
        raise ValueError("Data de referência inválida.")

    if season not in available_seasons(frame):
        raise ValueError("Temporada indisponível para previsão.")

    if home_team == away_team:
        raise ValueError("Selecione duas equipes diferentes.")

    season_frame = frame.loc[frame["season"] == season]

    if not (season_frame["date"].min() <= reference_date <= season_frame["date"].max()):
        raise ValueError("Data fora do período histórico da temporada.")

    rosters = build_season_rosters(frame)

    if not {home_team, away_team}.issubset(rosters[season]):
        raise ValueError("As equipes não pertencem à temporada selecionada.")

    # Nenhum resultado da data escolhida é incorporado ao histórico.
    history = frame.loc[frame["date"] < reference_date].copy()

    builder = FeatureBuilder(rosters)

    for match in history.itertuples(index=False):
        builder.record_match(
            season=match.season,
            date=match.date,
            home_team=match.home_team,
            away_team=match.away_team,
            home_goals=match.home_goals,
            away_goals=match.away_goals,
        )

    features = builder.snapshot(
        season=season,
        date=reference_date,
        home_team=home_team,
        away_team=away_team,
    )

    X = pd.DataFrame(
        [features],
        columns=list(FEATURE_COLUMNS),
        dtype="float64",
    )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Características inválidas para previsão.")

    home_sequence, home_mask = builder.sequence_for_team(home_team)
    away_sequence, away_mask = builder.sequence_for_team(away_team)

    # O placar real é preservado somente para demonstração posterior.
    actual = season_frame.loc[
        season_frame["date"].eq(reference_date)
        & season_frame["home_team"].eq(home_team)
        & season_frame["away_team"].eq(away_team)
    ]

    actual_score = None

    if not actual.empty:
        match = actual.iloc[0]

        actual_score = (
            int(match["home_goals"]),
            int(match["away_goals"]),
        )

    return MatchSnapshot(
        season=season,
        date=reference_date,
        home_team=home_team,
        away_team=away_team,
        tabular=PredictionTable(X=X),
        home_sequences=home_sequence[np.newaxis, ...].astype(np.float32),
        away_sequences=away_sequence[np.newaxis, ...].astype(np.float32),
        home_masks=home_mask[np.newaxis, ...],
        away_masks=away_mask[np.newaxis, ...],
        home_history=recent_matches(history, home_team),
        away_history=recent_matches(history, away_team),
        head_to_head=recent_head_to_head(history, home_team, away_team),
        actual_score=actual_score,
    )
