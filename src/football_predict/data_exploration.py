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


def calculate_result_percentages(
    train: pd.DataFrame,
) -> pd.DataFrame:
    """Calcula o percentual de cada resultado por temporada."""

    counts = pd.crosstab(
        train["season"],
        train["target"],
    ).reindex(
        columns=list(CLASS_LABELS),
        fill_value=0,
    )

    percentages = (
        counts.div(
            counts.sum(axis=1),
            axis=0,
        )
        * 100
    )

    return percentages.sort_index()


def calculate_mean_goals(
    train: pd.DataFrame,
) -> pd.DataFrame:
    """Calcula as médias de gols por temporada."""

    return train.groupby("season")[["home_goals", "away_goals"]].mean().sort_index()


def calculate_team_frequency(
    train: pd.DataFrame,
) -> pd.Series:
    """Calcula a quantidade de partidas disputadas por equipe."""

    teams = pd.concat(
        [
            train["home_team"],
            train["away_team"],
        ],
        ignore_index=True,
    )

    return teams.value_counts()


def build_training_summary(
    matches: pd.DataFrame,
) -> dict:
    """Constrói um resumo estatístico do conjunto de treinamento."""

    train = select_training_matches(matches)

    teams = calculate_team_frequency(train)

    total_goals = train["home_goals"] + train["away_goals"]

    class_counts = (
        train["target"]
        .value_counts()
        .reindex(
            list(CLASS_LABELS),
            fill_value=0,
        )
    )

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

    result_percentages = calculate_result_percentages(train)

    mean_goals = calculate_mean_goals(train)

    return {
        "first_season": int(train["season"].min()),
        "last_season": int(train["season"].max()),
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
        "result_distribution_by_season": {
            str(season): {str(target): round(float(value), 2) for target, value in row.items()}
            for season, row in result_percentages.iterrows()
        },
        "mean_goals_by_season": {
            str(season): {
                "home": round(float(row["home_goals"]), 4),
                "away": round(float(row["away_goals"]), 4),
            }
            for season, row in mean_goals.iterrows()
        },
        "team_frequency": {str(team): int(count) for team, count in teams.items()},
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
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_result_distribution_by_season(
    train: pd.DataFrame,
    destination: Path,
) -> None:
    """Gera a evolução percentual dos resultados por temporada."""

    percentages = calculate_result_percentages(train)

    fig, ax = plt.subplots(figsize=(12, 6))

    for target, label in CLASS_LABELS.items():
        ax.plot(
            percentages.index,
            percentages[target],
            marker="o",
            label=label,
        )

    ax.set_title("Evolução dos resultados por temporada")

    ax.set_xlabel("Temporada")
    ax.set_ylabel("Percentual de partidas (%)")

    ax.set_xticks(percentages.index)
    ax.tick_params(axis="x", rotation=45)

    ax.set_ylim(0, 100)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(destination, dpi=150)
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
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_mean_goals_by_season(
    train: pd.DataFrame,
    destination: Path,
) -> None:
    """Compara as médias de gols de mandantes e visitantes."""

    means = calculate_mean_goals(train)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        means.index,
        means["home_goals"],
        marker="o",
        label="Mandante",
    )

    ax.plot(
        means.index,
        means["away_goals"],
        marker="s",
        label="Visitante",
    )

    ax.set_title("Média de gols por temporada")

    ax.set_xlabel("Temporada")
    ax.set_ylabel("Média de gols por equipe")

    ax.set_xticks(means.index)
    ax.tick_params(axis="x", rotation=45)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_team_frequency(
    train: pd.DataFrame,
    destination: Path,
) -> None:
    """Gera o gráfico de frequência das equipes."""

    counts = calculate_team_frequency(train).sort_values()

    height = max(
        6,
        len(counts) * 0.3,
    )

    fig, ax = plt.subplots(figsize=(12, height))

    ax.barh(
        counts.index,
        counts.values,
    )

    ax.set_title("Quantidade de partidas por equipe")

    ax.set_xlabel("Quantidade de partidas")
    ax.set_ylabel("Equipe")

    fig.tight_layout()
    fig.savefig(destination, dpi=150)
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

    plot_result_distribution_by_season(
        train,
        report_dir / "result_distribution_by_season.png",
    )

    plot_goals_distribution(
        train,
        report_dir / "goals_distribution.png",
    )

    plot_mean_goals_by_season(
        train,
        report_dir / "mean_goals_by_season.png",
    )

    plot_team_frequency(
        train,
        report_dir / "team_frequency.png",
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
