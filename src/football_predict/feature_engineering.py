"""Construção de características históricas sem vazamento temporal."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from football_predict.config import (
    AWAY_WIN,
    DRAW,
    ELO_HOME_ADVANTAGE,
    ELO_INITIAL_RATING,
    ELO_K_FACTOR,
    FIRST_SEASON,
    HEAD_TO_HEAD_WINDOW,
    HOME_WIN,
    LAST_SEASON,
    RESULT_MAPPING,
    ROLLING_WINDOWS,
    SEQUENCE_LENGTH,
    VENUE_WINDOW,
)
from football_predict.data_preprocessing import (
    CLEAN_COLUMNS,
    parse_integer,
)

METADATA_COLUMNS = (
    "match_id",
    "season",
    "date",
    "home_team",
    "away_team",
)

TARGET_COLUMN = "target"

SEQUENCE_COLUMNS = (
    "goals_for",
    "goals_against",
    "points",
    "is_home",
)

FORM_FIELDS = (
    "matches",
    "avg_goals_for",
    "avg_goals_against",
    "win_rate",
    "draw_rate",
    "loss_rate",
    "points_rate",
)

BASE_SIDE_FEATURES = (
    "elo",
    "history_matches",
    "days_since_last_match",
    "season_matches",
    "season_points",
    "season_points_per_game",
    "season_goal_difference_per_game",
    "season_win_rate",
    "season_position",
    "season_position_relative",
)

FORM_GROUPS = (
    *(f"last_{window}" for window in ROLLING_WINDOWS),
    f"venue_last_{VENUE_WINDOW}",
    f"h2h_last_{HEAD_TO_HEAD_WINDOW}",
)

SIDE_FEATURES = (
    *BASE_SIDE_FEATURES,
    *(f"{group}_{name}" for group in FORM_GROUPS for name in FORM_FIELDS),
)

DIFFERENCE_FEATURES = (
    "elo_diff",
    "rest_days_diff",
    "season_points_per_game_diff",
    "season_position_relative_diff",
    "recent_points_rate_diff",
)

FEATURE_COLUMNS = (
    *(f"{side}_{name}" for side in ("home", "away") for name in SIDE_FEATURES),
    *DIFFERENCE_FEATURES,
)


@dataclass(frozen=True)
class HistoricalMatch:
    """Informações de uma partida na perspectiva de uma equipe."""

    goals_for: int
    goals_against: int
    points: int
    is_home: int


@dataclass
class TeamState:
    """Estado histórico de uma equipe."""

    elo: float = ELO_INITIAL_RATING

    history: list[HistoricalMatch] = field(default_factory=list)

    home_history: list[HistoricalMatch] = field(default_factory=list)

    away_history: list[HistoricalMatch] = field(default_factory=list)

    last_date: pd.Timestamp | None = None


@dataclass
class Standing:
    """Classificação esportiva acumulada de uma equipe."""

    matches: int = 0
    points: int = 0
    wins: int = 0
    goals_for: int = 0
    goals_against: int = 0

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against

    @property
    def ranking_key(self) -> tuple[int, int, int, int]:
        """Critérios simplificados de classificação."""

        return (
            self.points,
            self.wins,
            self.goal_difference,
            self.goals_for,
        )

    def update(self, match: HistoricalMatch) -> None:
        """Atualiza os indicadores após uma partida."""

        self.matches += 1
        self.points += match.points
        self.wins += int(match.points == 3)
        self.goals_for += match.goals_for
        self.goals_against += match.goals_against


@dataclass
class FeatureData:
    """Dados tabulares e sequenciais alinhados por partida."""

    frame: pd.DataFrame

    home_sequences: np.ndarray
    away_sequences: np.ndarray

    home_masks: np.ndarray
    away_masks: np.ndarray


def safe_divide(numerator: float, denominator: float) -> float:
    """Evita divisão por zero."""

    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_points(goals_for: int, goals_against: int) -> int:
    """Calcula a pontuação conquistada em uma partida."""

    if goals_for > goals_against:
        return 3

    if goals_for == goals_against:
        return 1

    return 0


def summarize_history(
    history: list[HistoricalMatch],
    window: int,
) -> dict[str, float | int]:
    """Calcula indicadores sobre as últimas partidas."""

    recent = history[-window:]

    count = len(recent)

    wins = sum(match.points == 3 for match in recent)
    draws = sum(match.points == 1 for match in recent)
    losses = sum(match.points == 0 for match in recent)

    goals_for = sum(match.goals_for for match in recent)
    goals_against = sum(match.goals_against for match in recent)

    points = sum(match.points for match in recent)

    return {
        "matches": count,
        "avg_goals_for": safe_divide(goals_for, count),
        "avg_goals_against": safe_divide(goals_against, count),
        "win_rate": safe_divide(wins, count),
        "draw_rate": safe_divide(draws, count),
        "loss_rate": safe_divide(losses, count),
        "points_rate": safe_divide(points, count * 3),
    }


def build_sequence(
    history: list[HistoricalMatch],
) -> tuple[np.ndarray, np.ndarray]:
    """Constrói uma sequência cronológica com máscara de preenchimento."""

    recent = history[-SEQUENCE_LENGTH:]

    sequence = np.zeros(
        (SEQUENCE_LENGTH, len(SEQUENCE_COLUMNS)),
        dtype=np.float32,
    )

    mask = np.zeros(
        SEQUENCE_LENGTH,
        dtype=bool,
    )

    for index, match in enumerate(recent):
        sequence[index] = [
            match.goals_for,
            match.goals_against,
            match.points,
            match.is_home,
        ]

        mask[index] = True

    return sequence, mask


def update_elo(
    home_elo: float,
    away_elo: float,
    home_goals: int,
    away_goals: int,
) -> tuple[float, float]:
    """Atualiza o Elo das equipes a partir de um resultado."""

    expected_home = 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + ELO_HOME_ADVANTAGE)) / 400.0))

    if home_goals > away_goals:
        actual_home = 1.0
    elif home_goals == away_goals:
        actual_home = 0.5
    else:
        actual_home = 0.0

    adjustment = ELO_K_FACTOR * (actual_home - expected_home)

    return (
        home_elo + adjustment,
        away_elo - adjustment,
    )


def validate_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Valida a estrutura do dataset de entrada."""

    missing = set(CLEAN_COLUMNS) - set(matches.columns)

    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing)}")

    frame = matches.loc[:, list(CLEAN_COLUMNS)].copy()

    if frame.empty:
        raise ValueError("O dataset de partidas está vazio.")

    if frame.isna().any().any():
        raise ValueError("O dataset possui valores ausentes.")

    for column in (
        "match_id",
        "season",
        "home_goals",
        "away_goals",
        "target",
    ):
        frame[column] = parse_integer(
            frame[column],
            column,
        )

    frame["date"] = pd.to_datetime(
        frame["date"],
        format="%Y-%m-%d",
        errors="raise",
    ).dt.normalize()

    if frame["date"].isna().any():
        raise ValueError("Existem datas inválidas.")

    if (
        not frame["season"]
        .between(
            FIRST_SEASON,
            LAST_SEASON,
        )
        .all()
    ):
        raise ValueError("Existem temporadas fora do período definido.")

    if frame["match_id"].le(0).any():
        raise ValueError("Existem identificadores inválidos.")

    if frame["match_id"].duplicated().any():
        raise ValueError("Existem identificadores duplicados.")

    if frame[["home_goals", "away_goals"]].lt(0).any().any():
        raise ValueError("Existem placares negativos.")

    for column in ("home_team", "away_team"):
        frame[column] = frame[column].astype("string").str.strip()

        if frame[column].eq("").any():
            raise ValueError("Existem nomes de equipes inválidos.")

    if frame["home_team"].eq(frame["away_team"]).any():
        raise ValueError("Uma equipe não pode enfrentar a si mesma.")

    if frame.duplicated(subset=["season", "home_team", "away_team"]).any():
        raise ValueError("Existem confrontos duplicados.")

    expected_targets = np.select(
        [
            frame["home_goals"] > frame["away_goals"],
            frame["home_goals"] < frame["away_goals"],
        ],
        [
            HOME_WIN,
            AWAY_WIN,
        ],
        default=DRAW,
    )

    if not np.array_equal(
        frame["target"].to_numpy(),
        expected_targets,
    ):
        raise ValueError("Existem classes incompatíveis com os placares.")

    mapped_results = frame["result"].map(RESULT_MAPPING)

    if not mapped_results.eq(frame["target"]).all():
        raise ValueError("Existem resultados incompatíveis com as classes.")

    schedule = pd.concat(
        [
            frame[["date", "home_team"]].rename(columns={"home_team": "team"}),
            frame[["date", "away_team"]].rename(columns={"away_team": "team"}),
        ],
        ignore_index=True,
    )

    if schedule.duplicated(subset=["date", "team"]).any():
        raise ValueError("Uma equipe possui mais de uma partida na mesma data.")

    return frame.sort_values(["date", "match_id"]).reset_index(drop=True)


def build_season_rosters(
    matches: pd.DataFrame,
) -> dict[int, set[str]]:
    """Identifica os clubes participantes de cada temporada."""

    return {
        int(season): (set(group["home_team"]) | set(group["away_team"]))
        for season, group in matches.groupby("season")
    }


class FeatureBuilder:
    """Mantém o estado esportivo conhecido antes de cada partida."""

    def __init__(
        self,
        season_rosters: dict[int, set[str]],
    ) -> None:
        self.teams: dict[str, TeamState] = {}

        self.head_to_head: dict[
            tuple[str, str],
            list[HistoricalMatch],
        ] = {}

        self.standings = {
            season: {team: Standing() for team in roster}
            for season, roster in season_rosters.items()
        }

    def team_state(self, team: str) -> TeamState:
        """Obtém ou inicializa o estado de uma equipe."""

        if team not in self.teams:
            self.teams[team] = TeamState()

        return self.teams[team]

    def calculate_position(
        self,
        season: int,
        team: str,
    ) -> tuple[int, float]:
        """Calcula a posição relativa antes da partida."""

        standings = self.standings[season]

        current = standings[team].ranking_key

        position = 1 + sum(standing.ranking_key > current for standing in standings.values())

        relative_position = safe_divide(
            position - 1,
            len(standings) - 1,
        )

        return position, relative_position

    def side_features(
        self,
        team: str,
        opponent: str,
        season: int,
        date: pd.Timestamp,
        is_home: bool,
    ) -> dict[str, float | int]:
        """Constrói as características de uma equipe."""

        state = self.team_state(team)

        standing = self.standings[season][team]

        position, relative_position = self.calculate_position(
            season,
            team,
        )

        rest_days = 0 if state.last_date is None else (date - state.last_date).days

        features = {
            "elo": state.elo,
            "history_matches": len(state.history),
            "days_since_last_match": rest_days,
            "season_matches": standing.matches,
            "season_points": standing.points,
            "season_points_per_game": safe_divide(
                standing.points,
                standing.matches,
            ),
            "season_goal_difference_per_game": safe_divide(
                standing.goal_difference,
                standing.matches,
            ),
            "season_win_rate": safe_divide(
                standing.wins,
                standing.matches,
            ),
            "season_position": position,
            "season_position_relative": relative_position,
        }

        for window in ROLLING_WINDOWS:
            summary = summarize_history(
                state.history,
                window,
            )

            features.update({f"last_{window}_{name}": value for name, value in summary.items()})

        venue_history = state.home_history if is_home else state.away_history

        venue_summary = summarize_history(
            venue_history,
            VENUE_WINDOW,
        )

        features.update(
            {f"venue_last_{VENUE_WINDOW}_{name}": value for name, value in venue_summary.items()}
        )

        h2h_history = self.head_to_head.get(
            (team, opponent),
            [],
        )

        h2h_summary = summarize_history(
            h2h_history,
            HEAD_TO_HEAD_WINDOW,
        )

        features.update(
            {f"h2h_last_{HEAD_TO_HEAD_WINDOW}_{name}": value for name, value in h2h_summary.items()}
        )

        return features

    def snapshot(
        self,
        season: int,
        date: pd.Timestamp,
        home_team: str,
        away_team: str,
    ) -> dict[str, float | int]:
        """Obtém as características anteriores ao confronto."""

        home = self.side_features(
            home_team,
            away_team,
            season,
            date,
            is_home=True,
        )

        away = self.side_features(
            away_team,
            home_team,
            season,
            date,
            is_home=False,
        )

        features = {
            **{f"home_{name}": value for name, value in home.items()},
            **{f"away_{name}": value for name, value in away.items()},
            "elo_diff": home["elo"] - away["elo"],
            "rest_days_diff": (home["days_since_last_match"] - away["days_since_last_match"]),
            "season_points_per_game_diff": (
                home["season_points_per_game"] - away["season_points_per_game"]
            ),
            "season_position_relative_diff": (
                home["season_position_relative"] - away["season_position_relative"]
            ),
            "recent_points_rate_diff": (home["last_5_points_rate"] - away["last_5_points_rate"]),
        }

        return features

    def sequence_for_team(
        self,
        team: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Obtém a sequência histórica de uma equipe."""

        return build_sequence(self.team_state(team).history)

    def record_match(
        self,
        season: int,
        date: pd.Timestamp,
        home_team: str,
        away_team: str,
        home_goals: int,
        away_goals: int,
    ) -> None:
        """Incorpora o resultado de uma partida já realizada."""

        home = self.team_state(home_team)
        away = self.team_state(away_team)

        home_match = HistoricalMatch(
            goals_for=home_goals,
            goals_against=away_goals,
            points=calculate_points(
                home_goals,
                away_goals,
            ),
            is_home=1,
        )

        away_match = HistoricalMatch(
            goals_for=away_goals,
            goals_against=home_goals,
            points=calculate_points(
                away_goals,
                home_goals,
            ),
            is_home=0,
        )

        home.elo, away.elo = update_elo(
            home.elo,
            away.elo,
            home_goals,
            away_goals,
        )

        home.history.append(home_match)
        home.home_history.append(home_match)

        away.history.append(away_match)
        away.away_history.append(away_match)

        home.last_date = date
        away.last_date = date

        self.head_to_head.setdefault(
            (home_team, away_team),
            [],
        ).append(home_match)

        self.head_to_head.setdefault(
            (away_team, home_team),
            [],
        ).append(away_match)

        self.standings[season][home_team].update(home_match)

        self.standings[season][away_team].update(away_match)


def build_features(
    matches: pd.DataFrame,
) -> FeatureData:
    """Constrói os dados tabulares e sequenciais cronologicamente."""

    frame = validate_matches(matches)

    season_rosters = build_season_rosters(frame)

    builder = FeatureBuilder(season_rosters)

    rows = []

    home_sequences = []
    away_sequences = []

    home_masks = []
    away_masks = []

    # Todas as partidas do mesmo dia são previstas antes
    # de seus resultados serem incorporados ao histórico.
    for date, daily_matches in frame.groupby(
        "date",
        sort=True,
    ):
        daily_rows = list(daily_matches.itertuples(index=False))

        for match in daily_rows:
            features = builder.snapshot(
                season=match.season,
                date=date,
                home_team=match.home_team,
                away_team=match.away_team,
            )

            home_sequence, home_mask = builder.sequence_for_team(match.home_team)

            away_sequence, away_mask = builder.sequence_for_team(match.away_team)

            rows.append(
                {
                    "match_id": match.match_id,
                    "season": match.season,
                    "date": date,
                    "home_team": match.home_team,
                    "away_team": match.away_team,
                    **features,
                    TARGET_COLUMN: match.target,
                }
            )

            home_sequences.append(home_sequence)
            away_sequences.append(away_sequence)

            home_masks.append(home_mask)
            away_masks.append(away_mask)

        for match in daily_rows:
            builder.record_match(
                season=match.season,
                date=date,
                home_team=match.home_team,
                away_team=match.away_team,
                home_goals=match.home_goals,
                away_goals=match.away_goals,
            )

    result = pd.DataFrame(rows)

    result = result.loc[
        :,
        [
            *METADATA_COLUMNS,
            *FEATURE_COLUMNS,
            TARGET_COLUMN,
        ],
    ]

    if not np.isfinite(result.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)).all():
        raise ValueError("Foram geradas características numéricas inválidas.")

    return FeatureData(
        frame=result,
        home_sequences=np.stack(home_sequences),
        away_sequences=np.stack(away_sequences),
        home_masks=np.stack(home_masks),
        away_masks=np.stack(away_masks),
    )
