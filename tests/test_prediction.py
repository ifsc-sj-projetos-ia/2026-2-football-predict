"""Testes das previsões e da distribuição dos modelos."""

import hashlib
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from tensorflow import keras

from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    build_features,
)
from football_predict.model_bundle import (
    artifact_hashes,
    export_model_bundle,
    install_model_bundle,
)
from football_predict.model_evaluation import (
    sha256_file,
    write_json,
)
from football_predict.prediction_features import (
    available_seasons,
    build_match_snapshot,
    load_history,
    season_teams,
)
from football_predict.prediction_service import (
    candidate_specs,
    load_frozen_evaluation,
    model_label,
    predict_match,
    prediction_rows,
)


@pytest.fixture
def snapshot(historical_matches):
    """Constrói uma previsão artificial de 2023."""

    return build_match_snapshot(
        historical_matches,
        season=2023,
        date="2023-04-15",
        home_team="Time B",
        away_team="Time A",
    )


@pytest.fixture
def prediction_artifacts(tmp_path):
    """Produz modelos pequenos para testar a inferência."""

    models_dir = tmp_path / "models"

    candidates = {}

    configurations = (
        (
            "xgboost",
            "ml/xgboost.joblib",
            list(FEATURE_COLUMNS),
            [0] * 8 + [1] * 7 + [2] * 5,
        ),
        (
            "elo_baseline",
            "evaluation/elo_baseline.joblib",
            ["elo_diff"],
            [0] * 12 + [1] * 4 + [2] * 4,
        ),
    )

    for name, filename, columns, targets in configurations:
        X = pd.DataFrame(
            np.zeros((len(targets), len(columns))),
            columns=columns,
        )

        model = DummyClassifier(strategy="prior")

        model.fit(X, targets)

        path = models_dir / filename

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(model, path)

        candidates[name] = {
            "kind": "ml",
            "file": filename,
            "sha256": sha256_file(path),
            "columns": columns,
        }

    tabular = keras.Input(
        shape=(len(FEATURE_COLUMNS),),
        name="tabular",
    )

    probabilities = keras.layers.Dense(
        3,
        activation="softmax",
        kernel_initializer="zeros",
        bias_initializer="zeros",
    )(tabular)

    network = keras.Model(
        inputs={"tabular": tabular},
        outputs=probabilities,
    )

    path = models_dir / "dl" / "mlp.keras"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    network.save(path)

    candidates["mlp"] = {
        "kind": "dl",
        "file": "dl/mlp.keras",
        "sha256": sha256_file(path),
        "columns": list(FEATURE_COLUMNS),
    }

    candidates["ensemble"] = {
        "kind": "ensemble",
        "members": [
            "xgboost",
            "elo_baseline",
        ],
    }

    candidates["ensemble_calibrated"] = {
        "kind": "temperature",
        "base": "ensemble",
        "temperature": 1.5,
    }

    selection = {
        "candidates": candidates,
        "selected_model": "xgboost",
        "decision_policy": {
            "draw_multiplier": 1.5,
        },
    }

    return selection, models_dir


def test_available_seasons(historical_matches):
    assert available_seasons(historical_matches) == [2023]


def test_season_teams(historical_matches):
    assert season_teams(
        historical_matches,
        2023,
    ) == ["Time A", "Time B"]


def test_load_history(historical_matches, tmp_path):
    path = tmp_path / "matches.csv"

    historical_matches.to_csv(
        path,
        index=False,
    )

    loaded = load_history(path)

    assert len(loaded) == len(historical_matches)

    assert loaded["date"].is_monotonic_increasing


def test_snapshot_contract(snapshot):
    assert snapshot.tabular.X.shape == (1, 95)

    assert list(snapshot.tabular.X.columns) == list(FEATURE_COLUMNS)

    assert snapshot.home_sequences.shape == (1, 10, 4)
    assert snapshot.away_sequences.shape == (1, 10, 4)

    assert snapshot.home_masks.shape == (1, 10)
    assert snapshot.away_masks.shape == (1, 10)

    assert snapshot.actual_score == (1, 1)


def test_snapshot_matches_original_feature_engineering(
    historical_matches,
    snapshot,
):
    features = build_features(historical_matches)

    row_index = features.frame.index[features.frame["match_id"] == 6][0]

    expected = features.frame.loc[
        row_index,
        list(FEATURE_COLUMNS),
    ].to_numpy(dtype=float)

    np.testing.assert_allclose(
        snapshot.tabular.X.to_numpy()[0],
        expected,
    )

    np.testing.assert_array_equal(
        snapshot.home_sequences[0],
        features.home_sequences[row_index],
    )

    np.testing.assert_array_equal(
        snapshot.away_sequences[0],
        features.away_sequences[row_index],
    )

    np.testing.assert_array_equal(
        snapshot.home_masks[0],
        features.home_masks[row_index],
    )

    np.testing.assert_array_equal(
        snapshot.away_masks[0],
        features.away_masks[row_index],
    )


def test_current_score_does_not_change_features(
    historical_matches,
    snapshot,
):
    modified = historical_matches.copy()

    selected = modified["match_id"] == 6

    modified.loc[selected, "home_goals"] = 9
    modified.loc[selected, "away_goals"] = 0
    modified.loc[selected, "result"] = "H"
    modified.loc[selected, "target"] = 0

    observed = build_match_snapshot(
        modified,
        2023,
        "2023-04-15",
        "Time B",
        "Time A",
    )

    assert observed.actual_score == (9, 0)

    pd.testing.assert_frame_equal(
        observed.tabular.X,
        snapshot.tabular.X,
    )

    np.testing.assert_array_equal(
        observed.home_sequences,
        snapshot.home_sequences,
    )


def test_same_day_and_future_results_are_excluded(
    historical_matches,
):
    extra = pd.DataFrame(
        [
            (
                7,
                2023,
                "2023-04-15",
                "Time C",
                "Time D",
                2,
                0,
                "H",
                0,
            ),
            (
                8,
                2023,
                "2023-04-22",
                "Time A",
                "Time B",
                3,
                0,
                "H",
                0,
            ),
        ],
        columns=historical_matches.columns,
    )

    history = pd.concat(
        [historical_matches, extra],
        ignore_index=True,
    )

    before = build_match_snapshot(
        history,
        2023,
        "2023-04-15",
        "Time B",
        "Time A",
    )

    selected = history["match_id"].isin([7, 8])

    history.loc[selected, "home_goals"] = 0
    history.loc[selected, "away_goals"] = 8
    history.loc[selected, "result"] = "A"
    history.loc[selected, "target"] = 2

    after = build_match_snapshot(
        history,
        2023,
        "2023-04-15",
        "Time B",
        "Time A",
    )

    pd.testing.assert_frame_equal(
        before.tabular.X,
        after.tabular.X,
    )

    np.testing.assert_array_equal(
        before.home_sequences,
        after.home_sequences,
    )

    np.testing.assert_array_equal(
        before.away_sequences,
        after.away_sequences,
    )


def test_hypothetical_match(historical_matches):
    result = build_match_snapshot(
        historical_matches,
        2023,
        "2023-04-15",
        "Time A",
        "Time B",
    )

    assert result.actual_score is None


@pytest.mark.parametrize(
    ("season", "date", "home", "away", "message"),
    [
        (
            2019,
            "2019-04-01",
            "Time A",
            "Time B",
            "Temporada indisponível",
        ),
        (
            2023,
            "2023-04-15",
            "Time A",
            "Time A",
            "equipes diferentes",
        ),
        (
            2023,
            "2023-04-15",
            "Time A",
            "Time C",
            "não pertencem",
        ),
        (
            2023,
            "2023-04-01",
            "Time A",
            "Time B",
            "Data fora",
        ),
    ],
)
def test_reject_invalid_match(
    historical_matches,
    season,
    date,
    home,
    away,
    message,
):
    with pytest.raises(
        ValueError,
        match=message,
    ):
        build_match_snapshot(
            historical_matches,
            season,
            date,
            home,
            away,
        )


def test_history_is_strictly_previous(snapshot):
    for history in (
        snapshot.home_history,
        snapshot.away_history,
        snapshot.head_to_head,
    ):
        assert (history["date"] < snapshot.date).all()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mlp", {"tabular"}),
        (
            "lstm",
            {
                "home_sequence",
                "away_sequence",
                "home_mask",
                "away_mask",
            },
        ),
        (
            "hybrid_lstm",
            {
                "tabular",
                "home_sequence",
                "away_sequence",
                "home_mask",
                "away_mask",
            },
        ),
    ],
)
def test_neural_network_inputs(
    snapshot,
    name,
    expected,
):
    assert set(snapshot.inputs_for(name)) == expected


def test_reject_unknown_architecture(snapshot):
    with pytest.raises(
        ValueError,
        match="Arquitetura desconhecida",
    ):
        snapshot.inputs_for("unknown")


def test_load_frozen_reports():
    selection, final = load_frozen_evaluation()

    assert selection["test_used"] is False
    assert final["test_used"] is True

    assert selection["selected_model"] == final["selected_model"]

    assert len(selection["candidates"]) == 22


def test_reject_modified_selection(tmp_path):
    selection, final = load_frozen_evaluation()

    selection_path = tmp_path / "selection.json"
    final_path = tmp_path / "test_results.json"

    selection["selected_model"] = "unknown"

    write_json(
        selection_path,
        selection,
    )

    write_json(
        final_path,
        final,
    )

    with pytest.raises(
        ValueError,
        match="seleção foi modificado",
    ):
        load_frozen_evaluation(
            selection_path,
            final_path,
        )


def test_candidate_dependency_order(prediction_artifacts):
    selection, _ = prediction_artifacts

    specs = candidate_specs(
        selection["candidates"],
        ["ensemble_calibrated"],
    )

    assert list(specs) == [
        "xgboost",
        "elo_baseline",
        "ensemble",
        "ensemble_calibrated",
    ]


def test_reject_unknown_candidate():
    with pytest.raises(
        ValueError,
        match="Modelo desconhecido",
    ):
        candidate_specs({}, ["unknown"])


def test_reject_circular_dependency():
    candidates = {
        "first": {
            "kind": "temperature",
            "base": "second",
        },
        "second": {
            "kind": "temperature",
            "base": "first",
        },
    }

    with pytest.raises(
        ValueError,
        match="Dependência circular",
    ):
        candidate_specs(candidates, ["first"])


def test_model_labels():
    assert model_label("xgboost") == "XGBoost"

    assert model_label("xgboost_calibrated") == "XGBoost — calibrado"

    assert model_label("unknown") == "unknown"


def test_prediction_pipeline(
    prediction_artifacts,
    snapshot,
):
    selection, models_dir = prediction_artifacts

    names = [
        "xgboost",
        "elo_baseline",
        "mlp",
        "ensemble",
        "ensemble_calibrated",
    ]

    results = predict_match(
        snapshot,
        selection,
        names,
        models_dir=models_dir,
    )

    assert list(results) == names

    for result in results.values():
        assert set(result.probabilities) == {0, 1, 2}

        assert sum(result.probabilities.values()) == pytest.approx(1)

    main = results["xgboost"]

    assert main.most_likely_class == 0
    assert main.adjusted_class == 1

    assert main.probabilities[0] == pytest.approx(0.4)
    assert main.probabilities[1] == pytest.approx(0.35)

    assert results["elo_baseline"].adjusted_class is None

    assert results["mlp"].probabilities[0] == pytest.approx(
        1 / 3,
        abs=1e-6,
    )

    expected = (results["xgboost"].probabilities[0] + results["elo_baseline"].probabilities[0]) / 2

    assert results["ensemble"].probabilities[0] == pytest.approx(expected)

    assert len(prediction_rows(results)) == 15


def test_reject_empty_prediction(
    prediction_artifacts,
    snapshot,
):
    selection, models_dir = prediction_artifacts

    with pytest.raises(
        ValueError,
        match="pelo menos um modelo",
    ):
        predict_match(
            snapshot,
            selection,
            [],
            models_dir=models_dir,
        )


def test_reject_modified_model(
    prediction_artifacts,
    snapshot,
):
    selection, models_dir = prediction_artifacts

    path = models_dir / "ml" / "xgboost.joblib"

    path.write_bytes(b"invalid")

    with pytest.raises(
        ValueError,
        match="Artefato incompatível",
    ):
        predict_match(
            snapshot,
            selection,
            ["xgboost"],
            models_dir=models_dir,
        )


def test_model_bundle_round_trip(
    prediction_artifacts,
    tmp_path,
):
    selection, models_dir = prediction_artifacts

    archive = tmp_path / "models.zip"

    destination = tmp_path / "installation"

    exported = export_model_bundle(
        selection,
        archive,
        models_dir=models_dir,
    )

    assert exported == 3

    installed = install_model_bundle(
        selection,
        archive,
        models_dir=destination,
    )

    assert installed == 3

    for filename, checksum in artifact_hashes(selection).items():
        assert sha256_file(destination / filename) == checksum

    assert (
        install_model_bundle(
            selection,
            archive,
            models_dir=destination,
        )
        == 0
    )


def test_bundle_rejects_unexpected_file(
    prediction_artifacts,
    tmp_path,
):
    selection, _ = prediction_artifacts

    archive = tmp_path / "invalid.zip"

    with ZipFile(archive, "w") as bundle:
        bundle.writestr(
            "../unexpected.joblib",
            b"invalid",
        )

    with pytest.raises(
        ValueError,
        match="Conteúdo do pacote",
    ):
        install_model_bundle(
            selection,
            archive,
            models_dir=tmp_path / "installation",
        )


def test_bundle_rejects_invalid_hash(
    prediction_artifacts,
    tmp_path,
):
    selection, models_dir = prediction_artifacts

    archive = tmp_path / "invalid.zip"

    destination = tmp_path / "installation"

    with ZipFile(archive, "w") as bundle:
        for filename in artifact_hashes(selection):
            content = (models_dir / filename).read_bytes()

            if filename == "ml/xgboost.joblib":
                content = b"invalid"

            bundle.writestr(filename, content)

    with pytest.raises(
        ValueError,
        match="Artefato incompatível",
    ):
        install_model_bundle(
            selection,
            archive,
            models_dir=destination,
        )

    assert not destination.exists()


def test_bundle_preserves_existing_models(
    prediction_artifacts,
    tmp_path,
):
    selection, models_dir = prediction_artifacts

    archive = tmp_path / "models.zip"

    destination = tmp_path / "installation"

    export_model_bundle(
        selection,
        archive,
        models_dir=models_dir,
    )

    existing = destination / "ml" / "xgboost.joblib"

    existing.parent.mkdir(parents=True)

    existing.write_bytes(b"existing model")

    with pytest.raises(
        ValueError,
        match="Já existe um artefato diferente",
    ):
        install_model_bundle(
            selection,
            archive,
            models_dir=destination,
        )

    assert existing.read_bytes() == b"existing model"


def test_reject_invalid_artifact_path():
    selection = {
        "candidates": {
            "invalid": {
                "kind": "ml",
                "file": "../model.joblib",
                "sha256": hashlib.sha256(b"invalid").hexdigest(),
            }
        }
    }

    with pytest.raises(
        ValueError,
        match="Caminho de artefato inválido",
    ):
        artifact_hashes(selection)
