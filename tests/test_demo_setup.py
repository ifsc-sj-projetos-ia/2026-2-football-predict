"""Testes da preparação de arquivos para a demonstração online."""

import hashlib
from io import BytesIO
from zipfile import ZipFile

import pytest

from football_predict import demo_setup


class FakeResponse:
    """Resposta HTTP mínima para o download do pacote."""

    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit):
        return self.content


def model_selection(filename, content):
    """Cria uma seleção mínima que preserva a verificação do artefato."""

    return {
        "candidates": {
            "sample": {
                "kind": "ml",
                "file": filename,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        }
    }


def test_prepare_demo_assets_downloads_and_installs_missing_files(tmp_path, monkeypatch):
    """Reproduz o primeiro início sem dados nem modelos locais."""

    filename = "ml/sample.joblib"
    model_content = b"modelo congelado"
    selection = model_selection(filename, model_content)

    bundle = BytesIO()

    with ZipFile(bundle, "w") as archive:
        archive.writestr(filename, model_content)

    bundle_bytes = bundle.getvalue()

    monkeypatch.setattr(
        demo_setup,
        "MODEL_BUNDLE_SHA256",
        hashlib.sha256(bundle_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        demo_setup,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(bundle_bytes),
    )
    monkeypatch.setattr(demo_setup, "load_frozen_evaluation", lambda: (selection, {}))

    def fake_download(destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dados originais")

    def fake_preprocess(source, destination, audit_path):
        assert source.read_bytes() == b"dados originais"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dados preparados")
        audit_path.write_text("{}")

    monkeypatch.setattr(demo_setup, "download_matches", fake_download)
    monkeypatch.setattr(demo_setup, "preprocess_matches", fake_preprocess)
    monkeypatch.setattr(demo_setup, "load_history", lambda path: path.read_bytes())

    root = tmp_path

    demo_setup.prepare_demo_assets(
        raw_path=root / "raw.csv",
        clean_path=root / "clean.csv",
        audit_path=root / "audit.json",
        models_dir=root / "models",
        bundle_path=root / "bundle.zip",
    )

    assert (root / "models" / filename).read_bytes() == model_content
    assert (root / "clean.csv").read_bytes() == b"dados preparados"

    # Inícios posteriores não precisam baixar nem processar novamente.
    monkeypatch.setattr(
        demo_setup,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("Download inesperado"),
    )

    demo_setup.prepare_demo_assets(
        raw_path=root / "raw.csv",
        clean_path=root / "clean.csv",
        audit_path=root / "audit.json",
        models_dir=root / "models",
        bundle_path=root / "bundle.zip",
    )


def test_download_model_bundle_rejects_wrong_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(
        demo_setup,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(b"pacote modificado"),
    )

    destination = tmp_path / "bundle.zip"

    with pytest.raises(ValueError, match="Release fixada"):
        demo_setup.download_model_bundle(destination)

    assert not destination.exists()


def test_prepare_demo_assets_rejects_existing_modified_model(tmp_path, monkeypatch):
    filename = "ml/sample.joblib"
    selection = model_selection(filename, b"modelo correto")

    monkeypatch.setattr(demo_setup, "load_frozen_evaluation", lambda: (selection, {}))
    monkeypatch.setattr(demo_setup, "load_history", lambda path: path.read_bytes())

    clean_path = tmp_path / "clean.csv"
    clean_path.write_bytes(b"dados preparados")

    model_path = tmp_path / "models" / filename
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"modelo modificado")

    with pytest.raises(ValueError, match="Artefato de modelo incompatível"):
        demo_setup.prepare_demo_assets(
            clean_path=clean_path,
            models_dir=tmp_path / "models",
        )
