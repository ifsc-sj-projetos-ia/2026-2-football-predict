"""Configurações gerais do FootballPredict AI."""

from pathlib import Path

# Diretórios do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Arquivos de dados
RAW_MATCHES_PATH = RAW_DATA_DIR / "matches.csv"
CLEAN_MATCHES_PATH = PROCESSED_DATA_DIR / "matches_clean.csv"

DATA_AUDIT_PATH = REPORTS_DIR / "data_audit.json"
EDA_REPORT_DIR = REPORTS_DIR / "eda"

# Engenharia de características
FEATURES_DIR = PROCESSED_DATA_DIR / "features"
FEATURES_AUDIT_PATH = REPORTS_DIR / "features_audit.json"

# Configurações de reprodutibilidade
RANDOM_STATE = 42

# Período histórico do Campeonato Brasileiro Série A
FIRST_SEASON = 2006
LAST_SEASON = 2025

# Limites cronológicos dos conjuntos de dados
TRAIN_END_SEASON = 2019
VALIDATION_END_SEASON = 2022

# Proporções aproximadas para divisão cronológica
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Configurações de desempenho histórico
ROLLING_WINDOWS = (3, 5, 10)
VENUE_WINDOW = 5
HEAD_TO_HEAD_WINDOW = 5

# Configurações do Elo Rating
ELO_INITIAL_RATING = 1500.0
ELO_K_FACTOR = 20.0
ELO_HOME_ADVANTAGE = 100.0

# Configurações das entradas sequenciais
SEQUENCE_LENGTH = 10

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
