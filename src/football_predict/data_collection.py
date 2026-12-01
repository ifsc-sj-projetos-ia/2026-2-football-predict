"""Coleta dos dados históricos do Campeonato Brasileiro Série A."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

from football_predict.config import RAW_MATCHES_PATH

SOURCE_REPOSITORY = "https://github.com/williamorim/brasileirao"

SOURCE_COMMIT = "95e92fe36aa9cef4e89c2a0b1bf5a6f2cadb3e51"

SOURCE_FILE = "data-raw/csv/matches.csv"

SOURCE_URL = (
    f"https://raw.githubusercontent.com/williamorim/brasileirao/{SOURCE_COMMIT}/{SOURCE_FILE}"
)

SOURCE_BLOB_SHA = "40648a4e540beed5f84cee4bcd995e6c26fe4956"

DOWNLOAD_TIMEOUT = 30


def calculate_git_blob_sha(content: bytes) -> str:
    """Calcula o identificador Git correspondente ao conteúdo do arquivo."""
    header = f"blob {len(content)}\0".encode()

    return hashlib.sha1(
        header + content,
        usedforsecurity=False,
    ).hexdigest()


def validate_raw_content(content: bytes) -> None:
    """Verifica se o arquivo corresponde à versão esperada da fonte."""
    if not content:
        raise ValueError("O arquivo de dados está vazio.")

    actual_sha = calculate_git_blob_sha(content)

    if actual_sha != SOURCE_BLOB_SHA:
        raise ValueError("O arquivo recebido não corresponde à versão esperada do dataset.")


def download_matches(
    destination: Path = RAW_MATCHES_PATH,
    force: bool = False,
) -> Path:
    """Baixa o dataset original e preserva uma cópia local."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() and not force:
        validate_raw_content(destination.read_bytes())

        print(f"Dataset já disponível em: {destination}")

        return destination

    request = Request(
        SOURCE_URL,
        headers={
            "User-Agent": "FootballPredict-AI",
        },
    )

    print("Realizando download do dataset do Brasileirão...")

    with urlopen(
        request,
        timeout=DOWNLOAD_TIMEOUT,
    ) as response:
        content = response.read()

    validate_raw_content(content)

    destination.write_bytes(content)

    print("Download concluído com sucesso.")
    print(f"Arquivo salvo em: {destination}")
    print(f"Tamanho do arquivo: {len(content)} bytes")

    return destination


def main() -> None:
    """Executa a coleta pela linha de comando."""

    parser = argparse.ArgumentParser(description="Coleta os dados históricos do Brasileirão.")

    parser.add_argument(
        "--force",
        action="store_true",
        help="Realiza novamente o download do dataset.",
    )

    args = parser.parse_args()

    download_matches(force=args.force)


if __name__ == "__main__":
    main()
