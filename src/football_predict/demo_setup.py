"""Preparação dos dados e modelos para a demonstração hospedada."""

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

from football_predict.config import (
    CLEAN_MATCHES_PATH,
    DATA_AUDIT_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    RAW_MATCHES_PATH,
)
from football_predict.data_collection import download_matches
from football_predict.data_preprocessing import preprocess_matches
from football_predict.model_bundle import artifact_hashes, install_model_bundle
from football_predict.prediction_features import load_history
from football_predict.prediction_service import load_frozen_evaluation

MODEL_BUNDLE_URL = (
    "https://github.com/ifsc-sj-projetos-ia/2026-2-football-predict/"
    "releases/download/1.0.0/footballpredict-models-v1.zip"
)

MODEL_BUNDLE_SHA256 = "bf53686a943f7975baf2d6c41157dd107603de2131f8b91439c988e8666c76ed"

MAX_BUNDLE_BYTES = 20 * 1024 * 1024


def bundle_is_valid(path: Path) -> bool:
    """Confirma que o arquivo corresponde à Release publicada."""

    if not path.exists():
        return False

    return hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_BUNDLE_SHA256


def download_model_bundle(destination: Path) -> Path:
    """Baixa o pacote publicado e verifica sua identidade antes de salvá-lo."""

    request = Request(
        MODEL_BUNDLE_URL,
        headers={"User-Agent": "FootballPredict-AI"},
    )

    with urlopen(request, timeout=60) as response:
        content = response.read(MAX_BUNDLE_BYTES + 1)

    if len(content) > MAX_BUNDLE_BYTES:
        raise ValueError("O pacote de modelos excede o limite esperado.")

    if hashlib.sha256(content).hexdigest() != MODEL_BUNDLE_SHA256:
        raise ValueError("O pacote de modelos não corresponde à Release fixada.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)

    return destination


def prepare_demo_assets(
    raw_path: Path = RAW_MATCHES_PATH,
    clean_path: Path = CLEAN_MATCHES_PATH,
    audit_path: Path = DATA_AUDIT_PATH,
    models_dir: Path = MODELS_DIR,
    bundle_path: Path = PROJECT_ROOT / "tmp" / "footballpredict-models-v1.zip",
) -> None:
    """Instala os arquivos ausentes sem treinar modelos ou alterar os relatórios."""

    selection, _ = load_frozen_evaluation()

    if not clean_path.exists():
        download_matches(raw_path)
        preprocess_matches(raw_path, clean_path, audit_path)

    load_history(clean_path)

    expected = artifact_hashes(selection)
    missing = False

    for filename, checksum in expected.items():
        path = models_dir / filename

        if not path.exists():
            missing = True
            continue

        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Artefato de modelo incompatível: {filename}")

    if missing:
        if not bundle_is_valid(bundle_path):
            download_model_bundle(bundle_path)

        install_model_bundle(selection, bundle_path, models_dir)
