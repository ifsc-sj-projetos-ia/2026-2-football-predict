"""Limpeza e validação dos dados históricos do Brasileirão."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from football_predict.config import (
    CLEAN_MATCHES_PATH,
    DATA_AUDIT_PATH,
    FIRST_SEASON,
    LAST_SEASON,
    RAW_MATCHES_PATH,
    RESULT_MAPPING,
    TRAIN_END_SEASON,
    VALIDATION_END_SEASON,
)
from football_predict.data_collection import (
    SOURCE_BLOB_SHA,
    SOURCE_COMMIT,
    SOURCE_REPOSITORY,
    SOURCE_URL,
    validate_raw_content,
)

REQUIRED_COLUMNS = (
    "id_match",
    "season",
    "date",
    "home",
    "score",
    "away",
)

CLEAN_COLUMNS = (
    "match_id",
    "season",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
    "target",
)

MATCH_KEY = [
    "season",
    "home_team",
    "away_team",
]

DUPLICATE_COLUMNS = [
    "season",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
]


def parse_integer(
    values: pd.Series,
    column_name: str,
) -> pd.Series:
    """Converte uma coluna para números inteiros sem perder informação."""

    numeric = pd.to_numeric(
        values,
        errors="raise",
    )

    if numeric.isna().any():
        raise ValueError(f"A coluna {column_name} possui valores ausentes.")

    if not np.isfinite(numeric).all():
        raise ValueError(f"A coluna {column_name} possui valores não finitos.")

    if numeric.mod(1).ne(0).any():
        raise ValueError(f"A coluna {column_name} possui valores não inteiros.")

    return numeric.astype("int64")


def normalize_team_names(values: pd.Series) -> pd.Series:
    """Remove espaços desnecessários sem modificar a identidade dos clubes."""

    normalized = values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)

    if normalized.isna().any() or normalized.eq("").any():
        raise ValueError("Foram encontrados nomes de equipes inválidos.")

    return normalized


def parse_scores(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Separa o placar em gols do mandante e do visitante."""

    scores = frame["score"].astype("string").str.strip()

    valid_scores = scores.str.fullmatch(
        r"[0-9]+x[0-9]+",
        na=False,
    )

    if not valid_scores.all():
        invalid_ids = frame.loc[
            ~valid_scores,
            "match_id",
        ].tolist()

        raise ValueError(f"Foram encontrados placares inválidos: {invalid_ids}")

    goals = scores.str.extract(r"^(?P<home_goals>[0-9]+)x(?P<away_goals>[0-9]+)$")

    return goals.astype("int64")


def clean_matches(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Limpa as partidas e retorna o dataset e o relatório de auditoria."""

    missing_columns = set(REQUIRED_COLUMNS) - set(raw.columns)

    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing_columns)}")

    frame = raw.loc[:, list(REQUIRED_COLUMNS)].copy()

    original_count = len(frame)

    frame["season"] = parse_integer(
        frame["season"],
        "season",
    )

    frame = frame.loc[
        frame["season"].between(
            FIRST_SEASON,
            LAST_SEASON,
        )
    ].copy()

    selected_count = len(frame)

    if frame.empty:
        raise ValueError("Nenhuma partida encontrada no período selecionado.")

    frame = frame.rename(
        columns={
            "id_match": "match_id",
            "home": "home_team",
            "away": "away_team",
        }
    )

    frame["match_id"] = parse_integer(
        frame["match_id"],
        "match_id",
    )

    if frame["match_id"].le(0).any():
        raise ValueError("Foram encontrados identificadores inválidos.")

    frame["date"] = pd.to_datetime(
        frame["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    if frame["date"].isna().any():
        raise ValueError("Foram encontradas datas ausentes.")

    date_year = frame["date"].dt.year

    valid_year = date_year.eq(frame["season"]) | date_year.eq(frame["season"] + 1)

    if not valid_year.all():
        raise ValueError("Foram encontradas datas incompatíveis com a temporada.")

    frame["home_team"] = normalize_team_names(frame["home_team"])

    frame["away_team"] = normalize_team_names(frame["away_team"])

    if frame["home_team"].eq(frame["away_team"]).any():
        raise ValueError("Uma equipe não pode enfrentar a si mesma.")

    goals = parse_scores(frame)

    frame["home_goals"] = goals["home_goals"]
    frame["away_goals"] = goals["away_goals"]

    # Ordena por ID para manter o menor identificador de uma partida duplicada.
    frame = frame.sort_values("match_id")

    duplicates = frame.duplicated(
        subset=DUPLICATE_COLUMNS,
        keep="first",
    )

    removed_ids = frame.loc[duplicates, "match_id"].astype(int).tolist()

    frame = frame.loc[~duplicates].copy()

    # Duplicatas conflitantes não devem ser removidas automaticamente.
    if frame["match_id"].duplicated().any():
        raise ValueError("Existem identificadores de partidas conflitantes.")

    if frame.duplicated(subset=MATCH_KEY).any():
        raise ValueError("Existem confrontos repetidos com informações conflitantes.")

    # Garante que uma equipe não aparece em duas partidas na mesma data.
    home_schedule = frame[["date", "home_team"]].rename(columns={"home_team": "team"})

    away_schedule = frame[["date", "away_team"]].rename(columns={"away_team": "team"})

    schedule = pd.concat(
        [home_schedule, away_schedule],
        ignore_index=True,
    )

    if schedule.duplicated(subset=["date", "team"]).any():
        raise ValueError("Uma equipe possui partidas duplicadas na mesma data.")

    # Criação da variável alvo.
    frame["result"] = np.select(
        [
            frame["home_goals"] > frame["away_goals"],
            frame["home_goals"] < frame["away_goals"],
        ],
        [
            "H",
            "A",
        ],
        default="D",
    )

    frame["target"] = frame["result"].map(RESULT_MAPPING).astype("int64")

    frame = (
        frame.loc[:, list(CLEAN_COLUMNS)].sort_values(["date", "match_id"]).reset_index(drop=True)
    )

    if frame.isna().any().any():
        raise ValueError("O dataset processado possui valores ausentes.")

    teams = set(frame["home_team"]) | set(frame["away_team"])

    matches_per_season = frame.groupby("season").size().sort_index()

    report = {
        "original_records": original_count,
        "records_outside_period": original_count - selected_count,
        "selected_records": selected_count,
        "duplicates_removed": len(removed_ids),
        "removed_match_ids": removed_ids,
        "clean_records": len(frame),
        "unique_teams": len(teams),
        "missing_values": int(frame.isna().sum().sum()),
        "first_date": frame["date"].min().strftime("%Y-%m-%d"),
        "last_date": frame["date"].max().strftime("%Y-%m-%d"),
        "matches_per_season": {
            str(season): int(count) for season, count in matches_per_season.items()
        },
    }

    return frame, report


def validate_season_coverage(
    frame: pd.DataFrame,
) -> None:
    """Valida a cobertura das temporadas da versão escolhida."""

    expected = {
        season: 379 if season == 2016 else 380
        for season in range(
            FIRST_SEASON,
            LAST_SEASON + 1,
        )
    }

    actual = frame.groupby("season").size().to_dict()

    if actual != expected:
        raise ValueError(f"Cobertura inesperada das temporadas: {actual}")

    for season, matches in frame.groupby("season"):
        teams = set(matches["home_team"]) | set(matches["away_team"])

        if len(teams) != 20:
            raise ValueError(f"A temporada {season} não possui exatamente 20 equipes.")

    # A temporada 2020 terminou em 2021.
    # Por isso, os conjuntos são definidos pela temporada, não pelo ano da data.
    train = frame.loc[frame["season"] <= TRAIN_END_SEASON]

    validation = frame.loc[
        frame["season"].between(
            TRAIN_END_SEASON + 1,
            VALIDATION_END_SEASON,
        )
    ]

    test = frame.loc[frame["season"] > VALIDATION_END_SEASON]

    if train.empty or validation.empty or test.empty:
        raise ValueError("Um dos conjuntos cronológicos está vazio.")

    if not (
        train["date"].max() < validation["date"].min()
        and validation["date"].max() < test["date"].min()
    ):
        raise ValueError("Os períodos de treinamento, validação e teste se sobrepõem.")


def preprocess_matches(
    source: Path = RAW_MATCHES_PATH,
    destination: Path = CLEAN_MATCHES_PATH,
    audit_path: Path = DATA_AUDIT_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Executa o processamento completo e salva os resultados."""

    content = source.read_bytes()

    validate_raw_content(content)

    raw = pd.read_csv(BytesIO(content))

    clean, report = clean_matches(raw)

    validate_season_coverage(clean)

    report["source"] = {
        "repository": SOURCE_REPOSITORY,
        "commit": SOURCE_COMMIT,
        "url": SOURCE_URL,
        "git_blob_sha": SOURCE_BLOB_SHA,
        "sha256": hashlib.sha256(content).hexdigest(),
    }

    report["season_range"] = [
        FIRST_SEASON,
        LAST_SEASON,
    ]

    report["known_limitations"] = [
        "Uma partida duplicada de 2016 foi removida.",
        "Chapecoense x Atlético MG de 2016 não foi disputada.",
        "As equipes foram mantidas com os nomes da fonte.",
        "Não foram inventados placares ou partidas.",
    ]

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    clean.to_csv(
        destination,
        index=False,
        date_format="%Y-%m-%d",
    )

    audit_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return clean, report


def main() -> None:
    """Executa a preparação pela linha de comando."""

    clean, report = preprocess_matches()

    print("Processamento concluído com sucesso.")
    print(f"Registros selecionados: {report['selected_records']}")
    print(f"Duplicatas removidas: {report['duplicates_removed']}")
    print(f"Partidas válidas: {len(clean)}")
    print(f"Equipes distintas: {report['unique_teams']}")
    print(f"Dataset salvo em: {CLEAN_MATCHES_PATH}")
    print(f"Auditoria salva em: {DATA_AUDIT_PATH}")


if __name__ == "__main__":
    main()
