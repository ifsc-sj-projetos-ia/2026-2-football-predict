"""Carregamento e validação dos dados utilizados pelas redes neurais."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np

from football_predict.config import FEATURES_DIR, SEQUENCE_LENGTH
from football_predict.feature_engineering import SEQUENCE_COLUMNS
from football_predict.model_data import ModelSplit, load_training_data

SEQUENCE_KEYS = {
    "match_ids",
    "target",
    "home_sequences",
    "away_sequences",
    "home_masks",
    "away_masks",
}


@dataclass
class DeepLearningSplit:
    """Dados tabulares e sequenciais alinhados por partida."""

    tabular: ModelSplit
    home_sequences: np.ndarray
    away_sequences: np.ndarray
    home_masks: np.ndarray
    away_masks: np.ndarray
    sequence_sha256: str

    @property
    def y(self) -> np.ndarray:
        """Retorna as classes utilizadas no treinamento."""

        return self.tabular.y.to_numpy(dtype=np.int64)

    def inputs_for(self, model_name: str) -> dict[str, np.ndarray]:
        """Seleciona as entradas exigidas pela arquitetura."""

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


@dataclass
class DeepLearningData:
    """Conjuntos utilizados durante o desenvolvimento."""

    train: DeepLearningSplit
    validation: DeepLearningSplit


def validate_sequence(
    sequence: np.ndarray,
    mask: np.ndarray,
    size: int,
) -> None:
    """Valida dimensões, máscaras e conteúdo das sequências."""

    expected_shape = (
        size,
        SEQUENCE_LENGTH,
        len(SEQUENCE_COLUMNS),
    )

    if sequence.shape != expected_shape:
        raise ValueError("Dimensões incompatíveis nas sequências.")

    if mask.shape != (size, SEQUENCE_LENGTH):
        raise ValueError("Dimensões incompatíveis nas máscaras.")

    if mask.dtype != np.dtype(bool):
        raise ValueError("As máscaras devem ser booleanas.")

    if not np.issubdtype(sequence.dtype, np.number):
        raise ValueError("As sequências devem ser numéricas.")

    if not np.isfinite(sequence).all():
        raise ValueError("Existem valores não finitos nas sequências.")

    if ((~mask[:, :-1]) & mask[:, 1:]).any():
        raise ValueError("As máscaras possuem lacunas inválidas.")

    if not np.all(sequence[~mask] == 0):
        raise ValueError("Preenchimento inválido nas sequências.")

    real_matches = sequence[mask]

    goals = real_matches[:, :2]
    points = real_matches[:, 2]
    venues = real_matches[:, 3]

    if (goals < 0).any() or not np.equal(goals, np.floor(goals)).all():
        raise ValueError("Existem gols inválidos nas sequências.")

    if not np.isin(points, [0, 1, 3]).all():
        raise ValueError("Existem pontuações inválidas nas sequências.")

    if not np.isin(venues, [0, 1]).all():
        raise ValueError("Existem indicadores de mando inválidos.")

    expected_points = np.select(
        [
            goals[:, 0] > goals[:, 1],
            goals[:, 0] == goals[:, 1],
        ],
        [3, 1],
        default=0,
    )

    if not np.array_equal(points, expected_points):
        raise ValueError("Pontuação incompatível com o placar histórico.")


def load_deep_learning_split(
    tabular: ModelSplit,
    path: Path,
) -> DeepLearningSplit:
    """Carrega sequências e confirma o alinhamento com o CSV."""

    content = path.read_bytes()

    with np.load(BytesIO(content), allow_pickle=False) as arrays:
        if set(arrays.files) != SEQUENCE_KEYS:
            raise ValueError("Contrato de dados sequenciais incompatível.")

        expected_ids = tabular.metadata["match_id"].to_numpy()
        expected_targets = tabular.y.to_numpy()

        if not np.array_equal(arrays["match_ids"], expected_ids):
            raise ValueError("Identificadores tabulares e sequenciais incompatíveis.")

        if not np.array_equal(arrays["target"], expected_targets):
            raise ValueError("Classes tabulares e sequenciais incompatíveis.")

        home_sequences = arrays["home_sequences"]
        away_sequences = arrays["away_sequences"]

        home_masks = arrays["home_masks"]
        away_masks = arrays["away_masks"]

    size = len(tabular.X)

    validate_sequence(home_sequences, home_masks, size)
    validate_sequence(away_sequences, away_masks, size)

    return DeepLearningSplit(
        tabular=tabular,
        home_sequences=home_sequences.astype(np.float32),
        away_sequences=away_sequences.astype(np.float32),
        home_masks=home_masks,
        away_masks=away_masks,
        sequence_sha256=hashlib.sha256(content).hexdigest(),
    )


def load_deep_learning_data(
    features_dir: Path = FEATURES_DIR,
) -> DeepLearningData:
    """Carrega somente os conjuntos de treinamento e validação."""

    data = load_training_data(features_dir)

    train = load_deep_learning_split(
        data.train,
        features_dir / "train_sequences.npz",
    )

    validation = load_deep_learning_split(
        data.validation,
        features_dir / "validation_sequences.npz",
    )

    return DeepLearningData(
        train=train,
        validation=validation,
    )
