"""Experimentos, seleção e avaliação final dos modelos."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
from tensorflow import keras

from football_predict.config import (
    FEATURES_DIR,
    LAST_SEASON,
    MODELS_DIR,
    REPORTS_DIR,
    VALIDATION_END_SEASON,
)
from football_predict.dl_data import (
    load_deep_learning_data,
    load_deep_learning_split,
)
from football_predict.dl_training import DL_REPORT_PATH, MODEL_NAMES
from football_predict.evaluation_methods import (
    average_probabilities,
    decision_metrics,
    fit_draw_multiplier,
    fit_temperature,
    grouped_permutation_importance,
    reliability_bins,
    temperature_scale,
)
from football_predict.feature_engineering import FEATURE_COLUMNS
from football_predict.ml_training import (
    CANDIDATE_PARAMETERS,
    ML_REPORT_PATH,
    build_model,
    describe_split,
)
from football_predict.model_data import CLASS_IDS, load_split
from football_predict.model_metrics import (
    calculate_metrics,
    predict_probabilities,
)

EVALUATION_DIR = REPORTS_DIR / "evaluation"

SELECTION_PATH = EVALUATION_DIR / "selection.json"

FINAL_REPORT_PATH = EVALUATION_DIR / "test_results.json"

ADJUSTMENT_SEASONS = (2020, 2021)
SELECTION_SEASON = 2022

ENSEMBLE_MEMBERS = (
    "random_forest",
    "xgboost",
    "hybrid_lstm",
)

BALANCED_MODELS = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)

CALIBRATION_MODELS = (
    *ENSEMBLE_MEMBERS,
    *(f"{name}_balanced" for name in BALANCED_MODELS),
    "ensemble",
)


def sha256_file(path: Path) -> str:
    """Calcula a identidade de um arquivo."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    """Carrega um relatório JSON."""

    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, report: dict) -> None:
    """Armazena um relatório de forma legível."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def describe_deep_split(split) -> dict:
    """Identifica os dados tabulares e sequenciais."""

    return {
        **describe_split(split.tabular),
        "sequence_sha256": split.sequence_sha256,
    }


def verify_report_data(report: dict, data, sequential: bool) -> None:
    """Confirma que os relatórios correspondem aos dados atuais."""

    if report["test_used"] is not False:
        raise ValueError("O relatório não preservou o conjunto de teste.")

    if report["class_ids"] != list(CLASS_IDS):
        raise ValueError("Classes incompatíveis no relatório.")

    if report["feature_columns"] != list(FEATURE_COLUMNS):
        raise ValueError("Características incompatíveis no relatório.")

    for name in ("train", "validation"):
        split = getattr(data, name)

        expected = report["data"][name]

        if expected["sha256"] != split.tabular.sha256:
            raise ValueError(f"Dataset tabular incompatível: {name}")

        if sequential and expected["sequence_sha256"] != split.sequence_sha256:
            raise ValueError(f"Dataset sequencial incompatível: {name}")


def original_model_specs(
    ml_report: dict,
    dl_report: dict,
) -> dict:
    """Registra os modelos originais sem modificá-los."""

    specs = {}

    configurations = (
        (
            "ml",
            ml_report,
            tuple(CANDIDATE_PARAMETERS),
            ".joblib",
        ),
        (
            "dl",
            dl_report,
            MODEL_NAMES,
            ".keras",
        ),
    )

    for kind, report, names, extension in configurations:
        if set(report["models"]) != set(names):
            raise ValueError(f"Conjunto de modelos incompatível: {kind}")

        for name in names:
            artifact = report["models"][name]["artifact"]

            filename = f"{name}{extension}"

            if artifact["file"] != filename:
                raise ValueError(f"Nome de artefato incompatível: {name}")

            specs[name] = {
                "kind": kind,
                "file": f"{kind}/{filename}",
                "sha256": artifact["sha256"],
                "columns": list(FEATURE_COLUMNS),
            }

    return specs


def load_artifact(models_dir: Path, spec: dict):
    """Carrega somente artefatos locais com a identidade esperada."""

    path = models_dir / spec["file"]

    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"Artefato incompatível: {path.name}")

    if spec["kind"] == "ml":
        return joblib.load(path)

    if spec["kind"] == "dl":
        return keras.models.load_model(
            path,
            compile=False,
        )

    raise ValueError("Tipo de artefato desconhecido.")


def predict_candidates(
    specs: dict,
    split,
    models_dir: Path,
) -> dict[str, np.ndarray]:
    """Produz probabilidades para os modelos e suas combinações."""

    predictions = {}

    for name, spec in specs.items():
        kind = spec["kind"]

        if kind == "ml":
            model = load_artifact(
                models_dir,
                spec,
            )

            X = split.tabular.X.loc[
                :,
                spec["columns"],
            ]

            values = predict_probabilities(
                model,
                X,
            )

        elif kind == "dl":
            model = load_artifact(
                models_dir,
                spec,
            )

            values = model(
                split.inputs_for(name),
                training=False,
            ).numpy()

        elif kind == "ensemble":
            values = average_probabilities([predictions[member] for member in spec["members"]])

        elif kind == "temperature":
            values = temperature_scale(
                predictions[spec["base"]],
                spec["temperature"],
            )

        else:
            raise ValueError(f"Tipo de candidato desconhecido: {kind}")

        predictions[name] = values

    return predictions


def train_extra_models(
    data,
    ml_report: dict,
    models_dir: Path,
) -> dict:
    """Treina candidatos adicionais somente sobre o treinamento."""

    destination = models_dir / "evaluation"

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    train = data.train.tabular

    configurations = [
        (
            "elo_baseline",
            "logistic_regression",
            ["elo_diff"],
            {"C": 1.0},
            False,
        ),
        (
            "logistic_without_h2h",
            "logistic_regression",
            [column for column in FEATURE_COLUMNS if "h2h" not in column],
            ml_report["models"]["logistic_regression"]["selected_parameters"],
            False,
        ),
    ]

    for name in BALANCED_MODELS:
        configurations.append(
            (
                f"{name}_balanced",
                name,
                list(FEATURE_COLUMNS),
                ml_report["models"][name]["selected_parameters"],
                True,
            )
        )

    weights = compute_sample_weight(
        class_weight="balanced",
        y=train.y,
    )

    specs = {}

    for name, family, columns, parameters, balanced in configurations:
        print(f"Treinando experimento: {name}")

        model = build_model(
            family,
            parameters,
        )

        X = train.X.loc[:, columns]

        if balanced:
            model.fit(
                X,
                train.y,
                classifier__sample_weight=weights,
            )
        else:
            model.fit(
                X,
                train.y,
            )

        artifact = destination / f"{name}.joblib"

        joblib.dump(
            model,
            artifact,
            compress=3,
        )

        specs[name] = {
            "kind": "ml",
            "family": family,
            "file": f"evaluation/{artifact.name}",
            "sha256": sha256_file(artifact),
            "columns": columns,
            "parameters": parameters,
            "balanced": balanced,
        }

    return specs


def validation_masks(data) -> tuple[np.ndarray, np.ndarray]:
    """Divide a validação entre ajustes e seleção."""

    seasons = data.validation.tabular.metadata["season"].to_numpy()

    expected = {
        *ADJUSTMENT_SEASONS,
        SELECTION_SEASON,
    }

    if set(seasons.tolist()) != expected:
        raise ValueError("As temporadas de validação estão incompletas.")

    adjustment = np.isin(
        seasons,
        ADJUSTMENT_SEASONS,
    )

    selection = seasons == SELECTION_SEASON

    return adjustment, selection


def metrics_by_season(
    split,
    probabilities: np.ndarray,
) -> dict:
    """Calcula as métricas separadamente por temporada."""

    seasons = split.tabular.metadata["season"].to_numpy()

    results = {}

    for season in sorted(set(seasons.tolist())):
        selected = seasons == season

        results[str(season)] = calculate_metrics(
            split.y[selected],
            probabilities[selected],
        )

    return results


def prepare_selection(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
    ml_report_path: Path = ML_REPORT_PATH,
    dl_report_path: Path = DL_REPORT_PATH,
    selection_path: Path = SELECTION_PATH,
    final_path: Path = FINAL_REPORT_PATH,
) -> dict:
    """Seleciona os candidatos sem acessar os dados de teste."""

    if final_path.exists():
        raise RuntimeError(
            "A avaliação final já foi realizada. Não altere a seleção após acessar o teste."
        )

    data = load_deep_learning_data(features_dir)

    ml_report = read_json(ml_report_path)
    dl_report = read_json(dl_report_path)

    verify_report_data(
        ml_report,
        data,
        sequential=False,
    )

    verify_report_data(
        dl_report,
        data,
        sequential=True,
    )

    adjustment_mask, selection_mask = validation_masks(data)

    specs = original_model_specs(
        ml_report,
        dl_report,
    )

    # Verifica os artefatos anteriores antes de treinar novos candidatos.
    for spec in specs.values():
        path = models_dir / spec["file"]

        if sha256_file(path) != spec["sha256"]:
            raise ValueError(f"Artefato incompatível: {path.name}")

    specs.update(
        train_extra_models(
            data,
            ml_report,
            models_dir,
        )
    )

    specs["ensemble"] = {
        "kind": "ensemble",
        "members": list(ENSEMBLE_MEMBERS),
    }

    predictions = predict_candidates(
        specs,
        data.validation,
        models_dir,
    )

    targets = data.validation.y

    calibration = {}

    for name in CALIBRATION_MODELS:
        fitted = fit_temperature(
            targets[adjustment_mask],
            predictions[name][adjustment_mask],
        )

        calibrated_name = f"{name}_calibrated"

        specs[calibrated_name] = {
            "kind": "temperature",
            "base": name,
            "temperature": fitted["temperature"],
        }

        predictions[calibrated_name] = temperature_scale(
            predictions[name],
            fitted["temperature"],
        )

        calibration[name] = fitted

    selection_metrics = {
        name: calculate_metrics(
            targets[selection_mask],
            probabilities[selection_mask],
        )
        for name, probabilities in predictions.items()
    }

    ranking = sorted(
        selection_metrics,
        key=lambda name: (
            selection_metrics[name]["log_loss"],
            name,
        ),
    )

    selected_model = ranking[0]

    selected_probabilities = predictions[selected_model]

    # Ajusta a decisão de empate usando apenas 2020 e 2021.
    fitted_decision = fit_draw_multiplier(
        targets[adjustment_mask],
        selected_probabilities[adjustment_mask],
    )

    multiplier = fitted_decision["multiplier"]

    original_decision = decision_metrics(
        targets[selection_mask],
        selected_probabilities[selection_mask],
    )

    adjusted_decision = decision_metrics(
        targets[selection_mask],
        selected_probabilities[selection_mask],
        multiplier,
    )

    # Mantém a regra padrão se o ajuste não melhorar o F1 Macro.
    if adjusted_decision["f1_macro"] <= original_decision["f1_macro"]:
        multiplier = 1.0

    final_decision = decision_metrics(
        targets[selection_mask],
        selected_probabilities[selection_mask],
        multiplier,
    )

    # Diagnóstico dos grupos usando o Random Forest original.
    random_forest = load_artifact(
        models_dir,
        specs["random_forest"],
    )

    importance = grouped_permutation_importance(
        random_forest,
        data.validation.tabular.X.iloc[selection_mask],
        targets[selection_mask],
    )

    report = {
        "schema_version": 1,
        "test_used": False,
        "selection_metric": "log_loss",
        "class_ids": list(CLASS_IDS),
        "feature_columns": list(FEATURE_COLUMNS),
        "adjustment_seasons": list(ADJUSTMENT_SEASONS),
        "selection_season": SELECTION_SEASON,
        "adjustment_matches": int(adjustment_mask.sum()),
        "selection_matches": int(selection_mask.sum()),
        "source_reports": {
            "ml": sha256_file(ml_report_path),
            "dl": sha256_file(dl_report_path),
        },
        "data": {
            "train": describe_deep_split(data.train),
            "validation": describe_deep_split(data.validation),
        },
        "candidates": specs,
        "calibration": calibration,
        "selection_metrics": selection_metrics,
        "ranking": ranking,
        "selected_model": selected_model,
        "decision_policy": {
            "draw_multiplier": multiplier,
            "adjustment_candidates": fitted_decision["candidates"],
            "default_selection_metrics": original_decision,
            "adjusted_selection_metrics": adjusted_decision,
            "selected_policy_metrics": final_decision,
        },
        "selected_validation_by_season": metrics_by_season(
            data.validation,
            selected_probabilities,
        ),
        "feature_importance": {
            "model": "random_forest",
            "season": SELECTION_SEASON,
            "groups": importance,
        },
        "limitations": [
            "Os modelos originais já utilizaram a validação completa.",
            "A seleção de 2022 não representa avaliação independente.",
            "O ajuste da decisão não modifica as probabilidades.",
            "A importância por permutação não demonstra causalidade.",
        ],
    }

    write_json(
        selection_path,
        report,
    )

    return report


def evaluate_frozen_models(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
    selection_path: Path = SELECTION_PATH,
    final_path: Path = FINAL_REPORT_PATH,
) -> dict:
    """Avalia os modelos congelados sem executar novos treinamentos."""

    if final_path.exists():
        raise RuntimeError("A avaliação final já existe.")

    manifest = read_json(selection_path)

    if manifest["schema_version"] != 1:
        raise ValueError("Versão de seleção incompatível.")

    if manifest["selection_metric"] != "log_loss":
        raise ValueError("Métrica de seleção incompatível.")

    data = load_deep_learning_data(features_dir)

    verify_report_data(
        manifest,
        data,
        sequential=True,
    )

    specs = manifest["candidates"]

    selected_model = manifest["selected_model"]

    if selected_model not in specs:
        raise ValueError("Modelo selecionado inexistente.")

    # Confirma que os modelos permanecem exatamente como na seleção.
    for spec in specs.values():
        if spec["kind"] not in ("ml", "dl"):
            continue

        path = models_dir / spec["file"]

        if sha256_file(path) != spec["sha256"]:
            raise ValueError(f"Artefato incompatível: {path.name}")

    # Somente a partir deste ponto o conjunto de teste é carregado.
    test_tabular = load_split(
        features_dir / "test_features.csv",
        VALIDATION_END_SEASON + 1,
        LAST_SEASON,
    )

    test = load_deep_learning_split(
        test_tabular,
        features_dir / "test_sequences.npz",
    )

    expected_seasons = set(
        range(
            VALIDATION_END_SEASON + 1,
            LAST_SEASON + 1,
        )
    )

    actual_seasons = set(test.tabular.metadata["season"].tolist())

    if actual_seasons != expected_seasons:
        raise ValueError("Temporadas de teste incompletas.")

    known_ids = set(data.train.tabular.metadata["match_id"]) | set(
        data.validation.tabular.metadata["match_id"]
    )

    test_ids = set(test.tabular.metadata["match_id"])

    if known_ids.intersection(test_ids):
        raise ValueError("Existem partidas repetidas entre os conjuntos.")

    if data.validation.tabular.metadata["date"].max() >= test.tabular.metadata["date"].min():
        raise ValueError("Validação e teste possuem períodos sobrepostos.")

    predictions = predict_candidates(
        specs,
        test,
        models_dir,
    )

    results = {
        name: calculate_metrics(
            test.y,
            probabilities,
        )
        for name, probabilities in predictions.items()
    }

    selected_probabilities = predictions[selected_model]

    multiplier = manifest["decision_policy"]["draw_multiplier"]

    report = {
        "schema_version": 1,
        "test_used": True,
        "selection_sha256": sha256_file(selection_path),
        "selected_model": selected_model,
        "selection_ranking": manifest["ranking"],
        "class_ids": list(CLASS_IDS),
        "data": {
            "test": describe_deep_split(test),
        },
        "test_metrics": results,
        "selected_model_by_season": metrics_by_season(
            test,
            selected_probabilities,
        ),
        "decision_policy": {
            "draw_multiplier": multiplier,
            "default_metrics": decision_metrics(
                test.y,
                selected_probabilities,
            ),
            "adjusted_metrics": decision_metrics(
                test.y,
                selected_probabilities,
                multiplier,
            ),
        },
        "reliability": reliability_bins(
            test.y,
            selected_probabilities,
        ),
        "baseline_reliability": reliability_bins(
            test.y,
            predictions["dummy_prior"],
        ),
        "baseline_comparison": {
            "dummy_prior_log_loss": results["dummy_prior"]["log_loss"],
            "elo_log_loss": results["elo_baseline"]["log_loss"],
            "selected_log_loss": results[selected_model]["log_loss"],
            "improvement_over_dummy": (
                results["dummy_prior"]["log_loss"] - results[selected_model]["log_loss"]
            ),
            "improvement_over_elo": (
                results["elo_baseline"]["log_loss"] - results[selected_model]["log_loss"]
            ),
        },
        "models_retrained_on_test": False,
    }

    write_json(
        final_path,
        report,
    )

    return report


def main() -> None:
    """Executa seleção ou avaliação final pela linha de comando."""

    parser = argparse.ArgumentParser(description="Avaliação dos modelos do FootballPredict AI")

    parser.add_argument(
        "stage",
        choices=("select", "test"),
    )

    args = parser.parse_args()

    if args.stage == "select":
        report = prepare_selection()

        ranking = report["ranking"]
        metrics = report["selection_metrics"]

    else:
        report = evaluate_frozen_models()

        ranking = report["selection_ranking"]
        metrics = report["test_metrics"]

    print("\nResultados:")

    for name in ranking:
        values = metrics[name]

        print(
            f"{name}: "
            f"Accuracy={values['accuracy']:.4f} | "
            f"F1 Macro={values['f1_macro']:.4f} | "
            f"Log Loss={values['log_loss']:.4f} | "
            f"Recall Empate={values['per_class']['1']['recall']:.4f}"
        )

    print(f"\nModelo selecionado: {report['selected_model']}")
    print(f"Conjunto de teste utilizado: {report['test_used']}")


if __name__ == "__main__":
    main()
