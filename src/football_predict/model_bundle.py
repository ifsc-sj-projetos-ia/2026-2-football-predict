"""Exportação e instalação dos artefatos congelados."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from football_predict.config import MODELS_DIR
from football_predict.prediction_service import load_frozen_evaluation


def artifact_hashes(selection: dict) -> dict[str, str]:
    """Obtém os arquivos necessários e seus identificadores."""

    artifacts = {}

    for spec in selection["candidates"].values():
        kind = spec["kind"]

        if kind not in ("ml", "dl"):
            continue

        filename = spec["file"]
        path = PurePosixPath(filename)

        valid_directories = {"ml", "evaluation"} if kind == "ml" else {"dl"}

        suffix = ".joblib" if kind == "ml" else ".keras"

        if (
            path.is_absolute()
            or len(path.parts) != 2
            or path.parts[0] not in valid_directories
            or path.suffix != suffix
            or path.as_posix() != filename
            or "\\" in filename
        ):
            raise ValueError(f"Caminho de artefato inválido: {filename}")

        checksum = spec["sha256"]

        if filename in artifacts and artifacts[filename] != checksum:
            raise ValueError(f"Identificadores incompatíveis: {filename}")

        artifacts[filename] = checksum

    if not artifacts:
        raise ValueError("Nenhum artefato encontrado na seleção.")

    return artifacts


def validate_artifact(
    filename: str,
    content: bytes,
    expected_hash: str,
) -> None:
    """Confirma a identidade de um artefato."""

    observed_hash = hashlib.sha256(content).hexdigest()

    if observed_hash != expected_hash:
        raise ValueError(f"Artefato incompatível: {filename}")


def export_model_bundle(
    selection: dict,
    destination: Path,
    models_dir: Path = MODELS_DIR,
) -> int:
    """Cria um ZIP contendo somente os modelos congelados."""

    expected = artifact_hashes(selection)

    contents = {}

    # Todos os arquivos são verificados antes da criação do ZIP.
    for filename, checksum in expected.items():
        content = (models_dir / filename).read_bytes()

        validate_artifact(
            filename,
            content,
            checksum,
        )

        contents[filename] = content

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with ZipFile(
        destination,
        mode="x",
        compression=ZIP_DEFLATED,
    ) as archive:
        for filename, content in contents.items():
            archive.writestr(
                filename,
                content,
            )

    return len(contents)


def install_model_bundle(
    selection: dict,
    source: Path,
    models_dir: Path = MODELS_DIR,
) -> int:
    """Instala os modelos sem sobrescrever artefatos diferentes."""

    expected = artifact_hashes(selection)

    contents = {}

    with ZipFile(source, mode="r") as archive:
        names = archive.namelist()

        if len(names) != len(set(names)):
            raise ValueError("O pacote possui arquivos duplicados.")

        if set(names) != set(expected):
            raise ValueError("Conteúdo do pacote incompatível.")

        for filename, checksum in expected.items():
            content = archive.read(filename)

            validate_artifact(
                filename,
                content,
                checksum,
            )

            contents[filename] = content

    # Verifica possíveis conflitos antes de escrever os arquivos.
    for filename, content in contents.items():
        destination = models_dir / filename

        if destination.exists():
            if destination.read_bytes() != content:
                raise ValueError(f"Já existe um artefato diferente: {filename}")

    installed = 0

    for filename, content in contents.items():
        destination = models_dir / filename

        if destination.exists():
            continue

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination.write_bytes(content)

        installed += 1

    return installed


def main() -> None:
    """Disponibiliza os comandos de exportação e instalação."""

    parser = argparse.ArgumentParser(description="Distribuição dos modelos do FootballPredict AI")

    parser.add_argument(
        "operation",
        choices=("export", "install"),
    )

    parser.add_argument(
        "archive",
        type=Path,
    )

    args = parser.parse_args()

    selection, _ = load_frozen_evaluation()

    if args.operation == "export":
        total = export_model_bundle(
            selection,
            args.archive,
        )

        print(f"Modelos exportados: {total}")
        print(f"Pacote criado: {args.archive}")

    else:
        total = install_model_bundle(
            selection,
            args.archive,
        )

        print(f"Novos modelos instalados: {total}")
        print("Integridade do pacote confirmada.")


if __name__ == "__main__":
    main()
