"""Testes das métricas de classificação probabilística."""

from types import SimpleNamespace

import numpy as np
import pytest

from football_predict.model_metrics import (
    calculate_metrics,
    evaluate_model,
    predict_probabilities,
    validate_probabilities,
)


def test_perfect_predictions():
    targets = [0, 1, 2]

    probabilities = np.eye(3)

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["balanced_accuracy"] == 1.0

    assert metrics["precision_macro"] == 1.0

    assert metrics["recall_macro"] == 1.0

    assert metrics["f1_macro"] == 1.0

    assert metrics["brier_score"] == 0.0

    assert metrics["log_loss"] == pytest.approx(
        0.0,
        abs=1e-12,
    )

    assert metrics["confusion_matrix"] == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_completely_incorrect_predictions():
    targets = [0, 1, 2]

    probabilities = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ]
    )

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    assert metrics["accuracy"] == 0.0

    assert metrics["f1_macro"] == 0.0

    assert metrics["brier_score"] == 2.0

    assert metrics["log_loss"] > 10.0


def test_uniform_probabilities():
    targets = [0, 1, 2]

    probabilities = np.full(
        (3, 3),
        1 / 3,
    )

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    assert metrics["log_loss"] == pytest.approx(np.log(3))

    assert metrics["brier_score"] == pytest.approx(2 / 3)


def test_majority_class_predictions():
    targets = [0, 0, 1, 2]

    probabilities = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )

    metrics = calculate_metrics(
        targets,
        probabilities,
    )

    assert metrics["accuracy"] == pytest.approx(0.5)

    assert metrics["balanced_accuracy"] == pytest.approx(1 / 3)

    assert metrics["per_class"]["0"]["recall"] == 1.0

    assert metrics["per_class"]["1"]["recall"] == 0.0

    assert metrics["per_class"]["2"]["recall"] == 0.0

    assert metrics["per_class"]["0"]["support"] == 2

    assert metrics["confusion_matrix"] == [
        [2, 0, 0],
        [1, 0, 0],
        [1, 0, 0],
    ]


def test_probability_rounding_is_normalized():
    probabilities = np.array([[0.3, 0.3, 0.4000001]])

    result = validate_probabilities(
        probabilities,
        expected_rows=1,
    )

    np.testing.assert_allclose(
        result.sum(axis=1),
        [1.0],
    )


def test_reject_empty_predictions():
    with pytest.raises(
        ValueError,
        match="pelo menos uma previsão",
    ):
        validate_probabilities(
            np.empty((0, 3)),
            expected_rows=0,
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([0.5, 0.3, 0.2]),
        np.array([[0.5, 0.5]]),
        np.array([[0.5, 0.3, 0.2]] * 2),
    ],
)
def test_reject_invalid_probability_dimensions(
    probabilities,
):
    with pytest.raises(
        ValueError,
        match="dimensões incompatíveis",
    ):
        validate_probabilities(
            probabilities,
            expected_rows=1,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_reject_non_finite_probabilities(
    invalid_value,
):
    probabilities = np.array([[invalid_value, 0.3, 0.2]])

    with pytest.raises(
        ValueError,
        match="valores não finitos",
    ):
        validate_probabilities(
            probabilities,
            expected_rows=1,
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([[-0.1, 0.5, 0.6]]),
        np.array([[1.1, 0.0, 0.0]]),
    ],
)
def test_reject_probabilities_outside_range(
    probabilities,
):
    with pytest.raises(
        ValueError,
        match="entre zero e um",
    ):
        validate_probabilities(
            probabilities,
            expected_rows=1,
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([[0.1, 0.2, 0.3]]),
        np.array([[0.6, 0.6, 0.6]]),
    ],
)
def test_reject_incorrect_probability_sum(
    probabilities,
):
    with pytest.raises(
        ValueError,
        match="devem somar um",
    ):
        validate_probabilities(
            probabilities,
            expected_rows=1,
        )


@pytest.mark.parametrize(
    "targets",
    [
        [],
        [[0, 1, 2]],
    ],
)
def test_reject_invalid_target_dimensions(targets):
    with pytest.raises(
        ValueError,
        match="vetor não vazio",
    ):
        calculate_metrics(
            targets,
            np.eye(3),
        )


def test_reject_unknown_target_class():
    with pytest.raises(
        ValueError,
        match="classes inválidas",
    ):
        calculate_metrics(
            [0, 1, 3],
            np.eye(3),
        )


def test_probability_class_order():
    model = SimpleNamespace(
        classes_=np.array([2, 0, 1]),
        predict_proba=lambda X: np.array([[0.2, 0.6, 0.2]]),
    )

    result = predict_probabilities(
        model,
        np.zeros((1, 2)),
    )

    np.testing.assert_allclose(
        result,
        [[0.6, 0.2, 0.2]],
    )


@pytest.mark.parametrize(
    "classes",
    [
        [0, 1],
        [0, 1, 3],
        [0, 0, 1],
        [[0, 1, 2]],
    ],
)
def test_reject_incompatible_model_classes(
    classes,
):
    model = SimpleNamespace(
        classes_=np.asarray(classes),
        predict_proba=lambda X: np.eye(3),
    )

    with pytest.raises(
        ValueError,
        match="classes esperadas",
    ):
        predict_probabilities(
            model,
            np.zeros((3, 2)),
        )


def test_evaluate_model():
    model = SimpleNamespace(
        classes_=np.array([0, 1, 2]),
        predict_proba=lambda X: np.eye(3),
    )

    metrics = evaluate_model(
        model,
        np.zeros((3, 2)),
        [0, 1, 2],
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["brier_score"] == 0.0
