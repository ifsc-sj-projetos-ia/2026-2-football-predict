"""Análise exploratória dos dados históricos do Brasileirão."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from football_predict.config import (
    CLASS_LABELS,
    CLEAN_MATCHES_PATH,
    EDA_REPORT_DIR,
    FIRST_SEASON,
    TRAIN_END_SEASON,
)


def select_training_matches(
    matches: pd.DataFrame,
) -> pd.DataFrame:
    """Seleciona apenas as temporadas destinadas ao treinamento."""

    train = matches.loc[
        matches["season"].between(
            FIRST_SEASON,
            TRAIN_END_SEASON,
        )
    ].copy()

    if train.empty:
        raise ValueError("Não existem partidas no período de treinamento.")

    return train


def build_training_summary(
    matches: pd.DataFrame,
) -> dict:
    """Constrói um resumo estatístico do conjunto de treinamento."""

    train = select_training_matches(matches)

    teams = set(train["home_team"]) | set(train["away_team"])

    total_goals = train["home_goals"] + train["away_goals"]

    class_counts = (
        train["target"]
        .value_counts()
        .reindex(
            list(CLASS_LABELS),
            fill_value=0,
        )
    )

    season_counts = train.groupby("season").size().sort_index()

    distribution = {
        str(target): {
            "label": CLASS_LABELS[target],
            "count": int(count),
            "percentage": round(
                float(count / len(train) * 100),
                2,
            ),
        }
        for target, count in class_counts.items()
    }

    return {
        "first_season": FIRST_SEASON,
        "last_season": TRAIN_END_SEASON,
        "matches": len(train),
        "unique_teams": len(teams),
        "total_goals": int(total_goals.sum()),
        "mean_goals_per_match": round(
            float(total_goals.mean()),
            4,
        ),
        "mean_home_goals": round(
            float(train["home_goals"].mean()),
            4,
        ),
        "mean_away_goals": round(
            float(train["away_goals"].mean()),
            4,
        ),
        "class_distribution": distribution,
        "matches_per_season": {str(season): int(count) for season, count in season_counts.items()},
    }


def plot_class_distribution(
    train: pd.DataFrame,
    destination: Path,
) -> None:
    """Gera o gráfico de distribuição dos resultados."""

    counts = (
        train["target"]
        .value_counts()
        .reindex(
            list(CLASS_LABELS),
            fill_value=0,
        )
    )

    labels = [CLASS_LABELS[target] for target in counts.index]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        labels,
        counts.values,
    )

    ax.bar_label(
        bars,
        padding=3,
    )

    ax.set_title("Distribuição dos resultados das partidas")

    ax.set_ylabel("Quantidade de partidas")

    ax.set_xlabel("Resultado")

    ax.margins(y=0.10)

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=150,
    )

    plt.close(fig)


def plot_matches_per_season(
    train: pd.DataFrame,
    destination: Path,
) -> None:
    """Gera o gráfico de quantidade de partidas por temporada."""

    counts = train.groupby("season").size().sort_index()

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        counts.index.astype(str),
        counts.values,
    )

    ax.set_title("Quantidade de partidas por temporada")

    ax.set_xlabel("Temporada")

    ax.set_ylabel("Quantidade de partidas")

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=150,
    )

    plt.close(fig)


def plot_goals_distribution(
    train: pd.DataFrame,
    destination: Path,
) -> None:
    """Gera o histograma da quantidade total de gols."""

    goals = train["home_goals"] + train["away_goals"]

    maximum = int(goals.max())

    bins = [value - 0.5 for value in range(maximum + 2)]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        goals,
        bins=bins,
        edgecolor="black",
    )

    ax.set_title("Distribuição de gols por partida")

    ax.set_xlabel("Total de gols")

    ax.set_ylabel("Quantidade de partidas")

    ax.set_xticks(range(maximum + 1))

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=150,
    )

    plt.close(fig)


def generate_eda_reports(
    matches: pd.DataFrame,
    report_dir: Path = EDA_REPORT_DIR,
) -> dict:
    """Gera os gráficos e o resumo da análise exploratória."""

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train = select_training_matches(matches)

    summary = build_training_summary(matches)

    plot_class_distribution(
        train,
        report_dir / "class_distribution.png",
    )

    plot_matches_per_season(
        train,
        report_dir / "matches_per_season.png",
    )

    plot_goals_distribution(
        train,
        report_dir / "goals_distribution.png",
    )

    summary_path = report_dir / "summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


def main() -> None:
    """Executa a análise exploratória pela linha de comando."""

    matches = pd.read_csv(CLEAN_MATCHES_PATH)

    summary = generate_eda_reports(matches)

    print("Análise exploratória concluída.")
    print(f"Partidas de treinamento: {summary['matches']}")
    print(f"Equipes distintas: {summary['unique_teams']}")
    print(f"Média de gols: {summary['mean_goals_per_match']}")
    print(f"Relatórios disponíveis em: {EDA_REPORT_DIR}")


if __name__ == "__main__":
    main()
