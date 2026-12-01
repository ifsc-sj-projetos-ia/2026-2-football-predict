"""Configurações gerais do FootballPredict AI."""

from pathlib import Path

# Diretórios do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Configurações de reprodutibilidade
RANDOM_STATE = 42

# Proporções para divisão cronológica dos dados
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Configurações de desempenho histórico
ROLLING_WINDOWS = (3, 5, 10)

# Classes possíveis de uma partida
HOME_WIN = 0
DRAW = 1
AWAY_WIN = 2

CLASS_LABELS = {
    HOME_WIN: "Vitória do mandante",
    DRAW: "Empate",
    AWAY_WIN: "Vitória do visitante",
}

# Conversão dos resultados presentes em datasets de futebol
RESULT_MAPPING = {
    "H": HOME_WIN,
    "D": DRAW,
    "A": AWAY_WIN,
}
