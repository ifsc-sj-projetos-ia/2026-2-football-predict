"""Métodos complementares de avaliação e melhoria dos classificadores."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from football_predict.config import RANDOM_STATE
from football_predict.model_data import CLASS_IDS
from football_predict.model_metrics import (
    calculate_metrics,
    predict_probabilities,
    validate_probabilities,
)

TEMPERATURE_OPTIONS = (
    0.75,
    0.9,
    1.0,
    1.1,
    1.25,
    1.5,
    2.0,
)

DRAW_MULTIPLIERS = (
    1.0,
    1.15,
    1.3,
    1.5,
    1.75,
    2.0,
)


def temperature_scale(
    probabilities: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Aplica uma temperatura às probabilidades multiclasse."""

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("A temperatura deve ser positiva e finita.")

    values = validate_probabilities(
        probabilities,
        len(probabilities),
    )

    if temperature == 1.0:
        return values

    logits = np.log(np.clip(values, 1e-15, 1.0)) / temperature

    logits -= logits.max(
        axis=1,
        keepdims=True,
    )

    transformed = np.exp(logits)

    return transformed / transformed.sum(
        axis=1,
        keepdims=True,
    )


def fit_temperature(
    y_true,
    probabilities: np.ndarray,
) -> dict:
    """Seleciona a temperatura exclusivamente pelos dados recebidos."""

    candidates = []

    for temperature in TEMPERATURE_OPTIONS:
        transformed = temperature_scale(
            probabilities,
            temperature,
        )

        metrics = calculate_metrics(
            y_true,
            transformed,
        )

        candidates.append(
            {
                "temperature": temperature,
                "log_loss": metrics["log_loss"],
            }
        )

    best = min(
        candidates,
        key=lambda item: (
            item["log_loss"],
            abs(item["temperature"] - 1.0),
        ),
    )

    return {
        "temperature": best["temperature"],
        "candidates": candidates,
    }


def average_probabilities(
    predictions: list[np.ndarray],
) -> np.ndarray:
    """Combina classificadores utilizando pesos iguais."""

    if not predictions:
        raise ValueError("Nenhum classificador informado.")

    size = len(predictions[0])

    arrays = [validate_probabilities(values, size) for values in predictions]

    return validate_probabilities(
        np.mean(arrays, axis=0),
        size,
    )


def classify_with_draw_multiplier(
    probabilities: np.ndarray,
    multiplier: float = 1.0,
) -> np.ndarray:
    """Ajusta somente a decisão de classe, sem modificar probabilidades."""

    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("O multiplicador deve ser positivo e finito.")

    scores = validate_probabilities(
        probabilities,
        len(probabilities),
    ).copy()

    scores[:, 1] *= multiplier

    return np.asarray(CLASS_IDS)[np.argmax(scores, axis=1)]


def decision_metrics(
    y_true,
    probabilities: np.ndarray,
    multiplier: float = 1.0,
) -> dict:
    """Avalia a política de decisão separadamente das probabilidades."""

    targets = np.asarray(y_true)

    values = validate_probabilities(
        probabilities,
        len(targets),
    )

    predictions = classify_with_draw_multiplier(
        values,
        multiplier,
    )

    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "f1_macro": float(
            f1_score(
                targets,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "draw_precision": float(
            precision_score(
                targets,
                predictions,
                labels=[1],
                average="macro",
                zero_division=0,
            )
        ),
        "draw_recall": float(
            recall_score(
                targets,
                predictions,
                labels=[1],
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=list(CLASS_IDS),
        ).tolist(),
    }


def fit_draw_multiplier(
    y_true,
    probabilities: np.ndarray,
) -> dict:
    """Seleciona o multiplicador pelo maior F1 Macro."""

    candidates = []

    for multiplier in DRAW_MULTIPLIERS:
        metrics = decision_metrics(
            y_true,
            probabilities,
            multiplier,
        )

        candidates.append(
            {
                "multiplier": multiplier,
                **metrics,
            }
        )

    best = min(
        candidates,
        key=lambda item: (
            -item["f1_macro"],
            abs(item["multiplier"] - 1.0),
        ),
    )

    return {
        "multiplier": best["multiplier"],
        "candidates": candidates,
    }


def reliability_bins(
    y_true,
    probabilities: np.ndarray,
    bins: int = 10,
) -> dict:
    """Agrupa probabilidades e frequências observadas por classe."""

    if bins < 1:
        raise ValueError("A quantidade de intervalos deve ser positiva.")

    targets = np.asarray(y_true)

    values = validate_probabilities(
        probabilities,
        len(targets),
    )

    result = {}

    for position, target in enumerate(CLASS_IDS):
        class_probabilities = values[:, position]

        observed = (targets == target).astype(float)

        indices = np.minimum(
            (class_probabilities * bins).astype(int),
            bins - 1,
        )

        rows = []

        for index in range(bins):
            selected = indices == index

            count = int(selected.sum())

            if count == 0:
                continue

            rows.append(
                {
                    "lower": index / bins,
                    "upper": (index + 1) / bins,
                    "count": count,
                    "mean_probability": float(class_probabilities[selected].mean()),
                    "observed_frequency": float(observed[selected].mean()),
                }
            )

        result[str(target)] = rows

    return result


def feature_groups(columns) -> dict[str, list[str]]:
    """Organiza as características em grupos esportivos."""

    groups = {
        "elo": [],
        "recent_form": [],
        "venue": [],
        "head_to_head": [],
        "season": [],
        "calendar": [],
        "history": [],
        "other": [],
    }

    for column in columns:
        if "elo" in column:
            group = "elo"

        elif "h2h" in column:
            group = "head_to_head"

        elif "venue" in column:
            group = "venue"

        elif "season" in column:
            group = "season"

        elif "days_since" in column or "rest_days" in column:
            group = "calendar"

        elif "history_matches" in column:
            group = "history"

        elif "last_" in column or "recent_" in column:
            group = "recent_form"

        else:
            group = "other"

        groups[group].append(column)

    return {name: values for name, values in groups.items() if values}


def grouped_permutation_importance(
    model,
    X,
    y_true,
    repeats: int = 3,
) -> dict:
    """Mede o impacto de embaralhar grupos de características."""

    if repeats < 1:
        raise ValueError("A quantidade de repetições deve ser positiva.")

    baseline = calculate_metrics(
        y_true,
        predict_probabilities(model, X),
    )["log_loss"]

    rng = np.random.default_rng(RANDOM_STATE)

    results = {}

    for group, columns in feature_groups(X.columns).items():
        differences = []

        for _ in range(repeats):
            shuffled = X.copy()

            order = rng.permutation(len(X))

            shuffled.loc[:, columns] = X.iloc[order].loc[:, columns].to_numpy()

            loss = calculate_metrics(
                y_true,
                predict_probabilities(model, shuffled),
            )["log_loss"]

            differences.append(loss - baseline)

        results[group] = {
            "columns": columns,
            "feature_count": len(columns),
            "mean_log_loss_increase": float(np.mean(differences)),
            "std": float(np.std(differences)),
        }

    return dict(
        sorted(
            results.items(),
            key=lambda item: (-item[1]["mean_log_loss_increase"]),
        )
    )
