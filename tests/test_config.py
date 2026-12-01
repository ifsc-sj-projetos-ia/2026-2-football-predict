"""Testes das configurações do projeto."""

import pytest

from football_predict.config import (
    AWAY_WIN,
    CLASS_LABELS,
    DRAW,
    HOME_WIN,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    RESULT_MAPPING,
    ROLLING_WINDOWS,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)


def test_data_split_proportions():
    total = TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE

    assert total == pytest.approx(1.0)


def test_data_split_values_are_positive():
    assert TRAIN_SIZE > 0
    assert VALIDATION_SIZE > 0
    assert TEST_SIZE > 0


def test_class_labels():
    assert CLASS_LABELS == {
        HOME_WIN: "Vitória do mandante",
        DRAW: "Empate",
        AWAY_WIN: "Vitória do visitante",
    }


def test_class_identifiers():
    assert (HOME_WIN, DRAW, AWAY_WIN) == (0, 1, 2)


def test_result_mapping():
    assert RESULT_MAPPING == {
        "H": HOME_WIN,
        "D": DRAW,
        "A": AWAY_WIN,
    }


def test_rolling_windows_are_positive():
    assert all(window > 0 for window in ROLLING_WINDOWS)


def test_rolling_windows_are_unique():
    assert len(ROLLING_WINDOWS) == len(set(ROLLING_WINDOWS))


@pytest.mark.parametrize(
    "directory",
    [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ],
)
def test_project_directories_exist(directory):
    assert directory.is_dir()
