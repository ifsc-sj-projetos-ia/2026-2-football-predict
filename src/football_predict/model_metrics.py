"""Métricas compartilhadas de classificação probabilística."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from football_predict.config import CLASS_LABELS
from football_predict.model_data import CLASS_IDS


def validate_probabilities(
    probabilities: np.ndarray,
    expected_rows: int,
) -> np.ndarray:
    """Valida probabilidades multiclasse e normaliza erros de arredondamento."""

    values = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    expected_shape = (
        expected_rows,
        len(CLASS_IDS),
    )

    if expected_rows <= 0:
        raise ValueError("É necessário possuir pelo menos uma previsão.")

    if values.shape != expected_shape:
        raise ValueError("As probabilidades possuem dimensões incompatíveis.")

    if not np.isfinite(values).all():
        raise ValueError("As probabilidades possuem valores não finitos.")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("As probabilidades devem estar entre zero e um.")

    totals = values.sum(axis=1)

    if not np.allclose(
        totals,
        1.0,
        atol=1e-6,
        rtol=0.0,
    ):
        raise ValueError("As probabilidades de cada partida devem somar um.")

    return values / totals[:, None]


def predict_probabilities(
    model,
    X,
) -> np.ndarray:
    """Obtém probabilidades na ordem oficial das classes do projeto."""

    classes = np.asarray(model.classes_)

    if (
        classes.ndim != 1
        or len(classes) != len(CLASS_IDS)
        or set(classes.tolist()) != set(CLASS_IDS)
    ):
        raise ValueError("O modelo não possui todas as classes esperadas.")

    probabilities = validate_probabilities(
        model.predict_proba(X),
        len(X),
    )

    positions = [int(np.flatnonzero(classes == target)[0]) for target in CLASS_IDS]

    return probabilities[:, positions]


def calculate_metrics(
    y_true,
    probabilities: np.ndarray,
) -> dict:
    """Calcula métricas gerais e individuais de classificação."""

    targets = np.asarray(y_true)

    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("A variável alvo deve ser um vetor não vazio.")

    if not np.isin(targets, CLASS_IDS).all():
        raise ValueError("A variável alvo possui classes inválidas.")

    values = validate_probabilities(
        probabilities,
        len(targets),
    )

    predictions = np.asarray(CLASS_IDS)[np.argmax(values, axis=1)]

    # Representação one-hot para o Brier Score multiclasse.
    one_hot = (targets[:, None] == np.asarray(CLASS_IDS)[None, :]).astype(np.float64)

    brier = np.mean(
        np.sum(
            (values - one_hot) ** 2,
            axis=1,
        )
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=list(CLASS_IDS),
        zero_division=0,
    )

    per_class = {
        str(target): {
            "label": CLASS_LABELS[target],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, target in enumerate(CLASS_IDS)
    }

    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                targets,
                predictions,
            )
        ),
        "precision_macro": float(
            precision_score(
                targets,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                targets,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                targets,
                predictions,
                labels=list(CLASS_IDS),
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                targets,
                values,
                labels=list(CLASS_IDS),
            )
        ),
        "brier_score": float(brier),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=list(CLASS_IDS),
        ).tolist(),
        "per_class": per_class,
    }


def evaluate_model(
    model,
    X,
    y,
) -> dict:
    """Avalia um classificador probabilístico já treinado."""

    probabilities = predict_probabilities(
        model,
        X,
    )

    return calculate_metrics(
        y,
        probabilities,
    )
