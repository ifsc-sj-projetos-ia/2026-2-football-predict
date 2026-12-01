"""Testes de integração da preparação e geração dos datasets."""

import hashlib
import json
from functools import partial

import numpy as np
import pandas as pd
import pytest

from football_predict import (
    data_collection,
    data_preprocessing,
    feature_dataset,
)
from football_predict.config import (
    FIRST_SEASON,
    LAST_SEASON,
    SEQUENCE_LENGTH,
)
from football_predict.data_preprocessing import (
    CLEAN_COLUMNS,
    REQUIRED_COLUMNS,
    clean_matches,
    parse_integer,
    validate_season_coverage,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    SEQUENCE_COLUMNS,
)


@pytest.fixture(scope="module")
def full_raw_dataset():
    """Gera temporadas artificiais com jogos de ida e volta."""

    teams = [f"Time {index:02d}" for index in range(1, 21)]

    rotation = teams.copy()

    rounds = []

    # Gera 19 rodadas sem repetir equipes na mesma rodada.
    for _ in range(len(teams) - 1):
        pairs = list(
            zip(
                rotation[:10],
                reversed(rotation[10:]),
                strict=True,
            )
        )

        rounds.append(pairs)

        rotation = [
            rotation[0],
            rotation[-1],
            *rotation[1:-1],
        ]

    # Gera o segundo turno invertendo os mandos.
    schedule = rounds + [[(away, home) for home, away in pairs] for pairs in rounds]

    rows = []

    match_id = 1

    scores = (
        "2x0",
        "1x1",
        "0x2",
    )

    for season in range(
        FIRST_SEASON,
        LAST_SEASON + 1,
    ):
        first_date = pd.Timestamp(
            year=season,
            month=4,
            day=1,
        )

        for round_index, pairs in enumerate(schedule):
            date = first_date + pd.Timedelta(days=round_index * 7)

            for pair_index, (home, away) in enumerate(pairs):
                # Simula uma partida não disputada em 2016.
                if season == 2016 and round_index == 37 and pair_index == 9:
                    continue

                rows.append(
                    {
                        "id_match": match_id,
                        "season": season,
                        "date": date.strftime("%Y-%m-%d"),
                        "home": home,
                        "score": scores[match_id % len(scores)],
                        "away": away,
                    }
                )

                match_id += 1

    # Simula o registro duplicado encontrado na fonte original.
    duplicate = next(row.copy() for row in rows if row["season"] == 2016)

    duplicate["id_match"] = match_id

    rows.append(duplicate)

    return pd.DataFrame(
        rows,
        columns=list(REQUIRED_COLUMNS),
    )


@pytest.fixture(scope="module")
def full_clean_dataset(full_raw_dataset):
    """Disponibiliza a base artificial após a limpeza."""

    clean, _ = clean_matches(full_raw_dataset)

    return clean


@pytest.mark.parametrize(
    ("invalid_value", "expected_message"),
    [
        (None, "valores ausentes"),
        (np.nan, "valores ausentes"),
        (np.inf, "valores não finitos"),
        (-np.inf, "valores não finitos"),
        (1.5, "valores não inteiros"),
    ],
)
def test_parse_integer_rejects_invalid_values(
    invalid_value,
    expected_message,
):
    values = pd.Series([1, invalid_value])

    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        parse_integer(values, "example")


def test_parse_integer_accepts_numeric_strings():
    values = pd.Series(["1", "2", "3"])

    result = parse_integer(
        values,
        "example",
    )

    assert result.tolist() == [1, 2, 3]
    assert result.dtype == np.dtype("int64")


def test_clean_matches_rejects_empty_period(
    full_raw_dataset,
):
    raw = full_raw_dataset.iloc[:3].copy()

    raw["season"] = LAST_SEASON + 1

    with pytest.raises(
        ValueError,
        match="Nenhuma partida encontrada",
    ):
        clean_matches(raw)


@pytest.mark.parametrize(
    "invalid_id",
    [0, -1],
)
def test_clean_matches_rejects_invalid_ids(
    full_raw_dataset,
    invalid_id,
):
    raw = full_raw_dataset.iloc[:3].copy()

    raw.loc[raw.index[0], "id_match"] = invalid_id

    with pytest.raises(
        ValueError,
        match="identificadores inválidos",
    ):
        clean_matches(raw)


def test_clean_matches_rejects_incompatible_date(
    full_raw_dataset,
):
    raw = full_raw_dataset.iloc[:3].copy()

    raw.loc[raw.index[0], "date"] = "2004-04-01"

    with pytest.raises(
        ValueError,
        match="datas incompatíveis",
    ):
        clean_matches(raw)


def test_clean_matches_rejects_blank_team(
    full_raw_dataset,
):
    raw = full_raw_dataset.iloc[:3].copy()

    raw.loc[raw.index[0], "home"] = "   "

    with pytest.raises(
        ValueError,
        match="nomes de equipes inválidos",
    ):
        clean_matches(raw)


def test_complete_season_coverage(
    full_clean_dataset,
):
    validate_season_coverage(full_clean_dataset)

    assert len(full_clean_dataset) == 7599

    counts = full_clean_dataset.groupby("season").size().to_dict()

    assert counts[2016] == 379

    for season, count in counts.items():
        if season != 2016:
            assert count == 380


def test_season_coverage_rejects_extra_team(
    full_clean_dataset,
):
    frame = full_clean_dataset.copy()

    frame.loc[
        frame.index[0],
        "home_team",
    ] = "Time desconhecido"

    with pytest.raises(
        ValueError,
        match="não possui exatamente 20 equipes",
    ):
        validate_season_coverage(frame)


@pytest.mark.parametrize(
    ("season", "new_date"),
    [
        (2019, "2020-12-31"),
        (2022, "2023-12-31"),
    ],
)
def test_season_coverage_rejects_overlapping_periods(
    full_clean_dataset,
    season,
    new_date,
):
    frame = full_clean_dataset.copy()

    index = frame.loc[frame["season"] == season].index[-1]

    frame.loc[index, "date"] = pd.Timestamp(new_date)

    with pytest.raises(
        ValueError,
        match="se sobrepõem",
    ):
        validate_season_coverage(frame)


def test_preprocessing_rejects_corrupted_source(
    tmp_path,
):
    source = tmp_path / "matches.csv"

    destination = tmp_path / "processed" / "matches_clean.csv"

    audit_path = tmp_path / "reports" / "data_audit.json"

    source.write_bytes(b"invalid dataset")

    with pytest.raises(
        ValueError,
        match="versão esperada",
    ):
        data_preprocessing.preprocess_matches(
            source=source,
            destination=destination,
            audit_path=audit_path,
        )

    assert not destination.exists()
    assert not audit_path.exists()


def test_complete_data_pipeline(
    tmp_path,
    monkeypatch,
    capsys,
    full_raw_dataset,
):
    """Executa a pipeline completa em diretórios temporários."""

    source = tmp_path / "matches.csv"

    clean_path = tmp_path / "processed" / "matches_clean.csv"

    data_audit_path = tmp_path / "reports" / "data_audit.json"

    features_dir = tmp_path / "processed" / "features"

    features_audit_path = tmp_path / "reports" / "features_audit.json"

    full_raw_dataset.to_csv(
        source,
        index=False,
    )

    content = source.read_bytes()

    expected_blob_sha = data_collection.calculate_git_blob_sha(content)

    # Substitui apenas a identidade esperada da fonte artificial.
    # A validação de integridade continua sendo executada.
    monkeypatch.setattr(
        data_collection,
        "SOURCE_BLOB_SHA",
        expected_blob_sha,
    )

    monkeypatch.setattr(
        data_preprocessing,
        "SOURCE_BLOB_SHA",
        expected_blob_sha,
    )

    # Redireciona os caminhos sem substituir a lógica de produção.
    monkeypatch.setattr(
        data_preprocessing,
        "preprocess_matches",
        partial(
            data_preprocessing.preprocess_matches,
            source=source,
            destination=clean_path,
            audit_path=data_audit_path,
        ),
    )

    monkeypatch.setattr(
        data_preprocessing,
        "CLEAN_MATCHES_PATH",
        clean_path,
    )

    monkeypatch.setattr(
        data_preprocessing,
        "DATA_AUDIT_PATH",
        data_audit_path,
    )

    data_preprocessing.main()

    preprocessing_output = capsys.readouterr().out

    assert "Processamento concluído com sucesso" in preprocessing_output

    assert clean_path.is_file()
    assert data_audit_path.is_file()

    clean = pd.read_csv(
        clean_path,
        parse_dates=["date"],
    )

    assert len(clean) == 7599

    assert list(clean.columns) == list(CLEAN_COLUMNS)

    assert clean["match_id"].is_unique

    assert clean["date"].is_monotonic_increasing

    assert not clean.isna().any().any()

    assert set(clean["target"]) == {0, 1, 2}

    data_audit = json.loads(data_audit_path.read_text(encoding="utf-8"))

    assert data_audit["selected_records"] == 7600

    assert data_audit["clean_records"] == 7599

    assert data_audit["duplicates_removed"] == 1

    assert data_audit["unique_teams"] == 20

    assert data_audit["missing_values"] == 0

    assert data_audit["matches_per_season"]["2016"] == 379

    assert data_audit["source"]["git_blob_sha"] == (expected_blob_sha)

    assert data_audit["source"]["sha256"] == (hashlib.sha256(content).hexdigest())

    # Executa a geração dos datasets tabulares e sequenciais.
    monkeypatch.setattr(
        feature_dataset,
        "CLEAN_MATCHES_PATH",
        clean_path,
    )

    monkeypatch.setattr(
        feature_dataset,
        "FEATURES_DIR",
        features_dir,
    )

    monkeypatch.setattr(
        feature_dataset,
        "FEATURES_AUDIT_PATH",
        features_audit_path,
    )

    monkeypatch.setattr(
        feature_dataset,
        "export_feature_datasets",
        partial(
            feature_dataset.export_feature_datasets,
            destination=features_dir,
            audit_path=features_audit_path,
        ),
    )

    feature_dataset.main()

    feature_output = capsys.readouterr().out

    assert "Engenharia de características concluída" in feature_output

    assert features_audit_path.is_file()

    features_audit = json.loads(features_audit_path.read_text(encoding="utf-8"))

    assert features_audit["matches"] == 7599

    assert features_audit["feature_count"] == len(FEATURE_COLUMNS)

    assert features_audit["total_tabular_columns"] == 101

    assert features_audit["source_clean_sha256"] == (
        hashlib.sha256(clean_path.read_bytes()).hexdigest()
    )

    expected_counts = {
        "train": 5319,
        "validation": 1140,
        "test": 1140,
    }

    observed_ids = set()

    for name, expected_count in expected_counts.items():
        csv_path = features_dir / f"{name}_features.csv"

        sequence_path = features_dir / f"{name}_sequences.npz"

        assert csv_path.is_file()

        assert sequence_path.is_file()

        frame = pd.read_csv(csv_path)

        assert len(frame) == expected_count

        assert len(frame.columns) == 101

        assert frame["match_id"].is_unique

        current_ids = set(frame["match_id"])

        assert not observed_ids.intersection(current_ids)

        observed_ids.update(current_ids)

        assert np.isfinite(
            frame.loc[
                :,
                list(FEATURE_COLUMNS),
            ].to_numpy(dtype=float)
        ).all()

        assert features_audit["splits"][name]["matches"] == expected_count

        with np.load(
            sequence_path,
            allow_pickle=False,
        ) as arrays:
            np.testing.assert_array_equal(
                frame["match_id"].to_numpy(),
                arrays["match_ids"],
            )

            np.testing.assert_array_equal(
                frame["target"].to_numpy(),
                arrays["target"],
            )

            expected_shape = (
                expected_count,
                SEQUENCE_LENGTH,
                len(SEQUENCE_COLUMNS),
            )

            for side in ("home", "away"):
                sequences = arrays[f"{side}_sequences"]

                masks = arrays[f"{side}_masks"]

                assert sequences.shape == expected_shape

                assert masks.shape == (
                    expected_count,
                    SEQUENCE_LENGTH,
                )

                assert masks.dtype == np.dtype(bool)

                assert np.isfinite(sequences).all()

                assert np.all(sequences[~masks] == 0)

    assert len(observed_ids) == 7599

    assert observed_ids == set(clean["match_id"])
