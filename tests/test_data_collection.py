"""Testes da coleta dos dados históricos."""

from io import BytesIO

import pytest

from football_predict import data_collection


@pytest.fixture
def valid_content(monkeypatch):
    content = b"id_match,season,date,home,score,away\n1,2024,2024-04-14,Time A,2x0,Time B\n"

    expected_sha = data_collection.calculate_git_blob_sha(content)

    monkeypatch.setattr(
        data_collection,
        "SOURCE_BLOB_SHA",
        expected_sha,
    )

    return content


def test_source_url_uses_fixed_commit():
    assert data_collection.SOURCE_COMMIT in data_collection.SOURCE_URL
    assert len(data_collection.SOURCE_COMMIT) == 40


def test_validate_valid_content(valid_content):
    data_collection.validate_raw_content(valid_content)


def test_reject_empty_content():
    with pytest.raises(
        ValueError,
        match="vazio",
    ):
        data_collection.validate_raw_content(b"")


def test_reject_invalid_content(valid_content):
    with pytest.raises(
        ValueError,
        match="versão esperada",
    ):
        data_collection.validate_raw_content(valid_content + b"invalid")


def test_download_matches(
    tmp_path,
    monkeypatch,
    valid_content,
):
    destination = tmp_path / "matches.csv"

    def fake_urlopen(request, timeout):
        assert request.full_url == data_collection.SOURCE_URL
        assert timeout == data_collection.DOWNLOAD_TIMEOUT

        return BytesIO(valid_content)

    monkeypatch.setattr(
        data_collection,
        "urlopen",
        fake_urlopen,
    )

    result = data_collection.download_matches(destination)

    assert result == destination
    assert destination.read_bytes() == valid_content


def test_reuse_existing_dataset(
    tmp_path,
    monkeypatch,
    valid_content,
):
    destination = tmp_path / "matches.csv"

    destination.write_bytes(valid_content)

    def unexpected_download(*args, **kwargs):
        pytest.fail("Não deveria realizar um novo download.")

    monkeypatch.setattr(
        data_collection,
        "urlopen",
        unexpected_download,
    )

    result = data_collection.download_matches(destination)

    assert result == destination
    assert destination.read_bytes() == valid_content


def test_force_download(
    tmp_path,
    monkeypatch,
    valid_content,
):
    destination = tmp_path / "matches.csv"

    destination.write_bytes(b"arquivo antigo")

    def fake_urlopen(request, timeout):
        return BytesIO(valid_content)

    monkeypatch.setattr(
        data_collection,
        "urlopen",
        fake_urlopen,
    )

    data_collection.download_matches(
        destination,
        force=True,
    )

    assert destination.read_bytes() == valid_content


def test_invalid_download_is_not_saved(
    tmp_path,
    monkeypatch,
    valid_content,
):
    destination = tmp_path / "matches.csv"

    def fake_urlopen(request, timeout):
        return BytesIO(b"invalid")

    monkeypatch.setattr(
        data_collection,
        "urlopen",
        fake_urlopen,
    )

    with pytest.raises(
        ValueError,
        match="versão esperada",
    ):
        data_collection.download_matches(destination)

    assert not destination.exists()


def test_reject_corrupted_local_dataset(
    tmp_path,
    valid_content,
):
    destination = tmp_path / "matches.csv"

    destination.write_bytes(b"corrupted")

    with pytest.raises(
        ValueError,
        match="versão esperada",
    ):
        data_collection.download_matches(destination)
