"""Serviço de previsão utilizando os modelos congelados."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from football_predict.config import CLASS_LABELS, MODELS_DIR
from football_predict.evaluation_methods import classify_with_draw_multiplier
from football_predict.feature_engineering import FEATURE_COLUMNS
from football_predict.model_data import CLASS_IDS
from football_predict.model_evaluation import (
    FINAL_REPORT_PATH,
    SELECTION_PATH,
    predict_candidates,
    read_json,
    sha256_file,
)
from football_predict.model_metrics import validate_probabilities
from football_predict.prediction_features import MatchSnapshot

MODEL_LABELS = {
    "dummy_most_frequent": "Dummy — classe majoritária",
    "dummy_prior": "Dummy — probabilidades históricas",
    "logistic_regression": "Regressão Logística",
    "decision_tree": "Árvore de Decisão",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "lstm": "LSTM",
    "hybrid_lstm": "LSTM híbrida",
    "elo_baseline": "Baseline Elo",
    "logistic_without_h2h": "Regressão sem confrontos diretos",
    "logistic_regression_balanced": "Regressão Logística balanceada",
    "random_forest_balanced": "Random Forest balanceado",
    "xgboost_balanced": "XGBoost balanceado",
    "ensemble": "Ensemble",
}


@dataclass
class PredictionResult:
    """Probabilidades e decisões produzidas por um candidato."""

    model: str
    probabilities: dict[int, float]
    most_likely_class: int
    adjusted_class: int | None


def model_label(name: str) -> str:
    """Retorna um nome legível para cada candidato."""

    if name.endswith("_calibrated"):
        original = name.removesuffix("_calibrated")
        return f"{model_label(original)} — calibrado"

    return MODEL_LABELS.get(name, name)


def load_frozen_evaluation(
    selection_path: Path = SELECTION_PATH,
    final_path: Path = FINAL_REPORT_PATH,
) -> tuple[dict, dict]:
    """Carrega e verifica a correspondência dos relatórios congelados."""

    selection = read_json(selection_path)
    final = read_json(final_path)

    if selection["schema_version"] != 1 or final["schema_version"] != 1:
        raise ValueError("Versão de relatório incompatível.")

    if selection["test_used"] is not False:
        raise ValueError("Relatório de seleção inválido.")

    if final["test_used"] is not True:
        raise ValueError("A avaliação final não foi concluída.")

    if final["models_retrained_on_test"] is not False:
        raise ValueError("O relatório indica treinamento sobre o teste.")

    if final["selection_sha256"] != sha256_file(selection_path):
        raise ValueError("O relatório de seleção foi modificado.")

    if selection["selected_model"] != final["selected_model"]:
        raise ValueError("Modelos selecionados incompatíveis.")

    if selection["class_ids"] != list(CLASS_IDS):
        raise ValueError("Classes de seleção incompatíveis.")

    if final["class_ids"] != list(CLASS_IDS):
        raise ValueError("Classes de avaliação incompatíveis.")

    if selection["feature_columns"] != list(FEATURE_COLUMNS):
        raise ValueError("Características incompatíveis.")

    candidates = selection["candidates"]

    if selection["selected_model"] not in candidates:
        raise ValueError("Modelo selecionado inexistente.")

    if set(selection["ranking"]) != set(candidates):
        raise ValueError("Ranking de seleção incompatível.")

    if selection["ranking"][0] != selection["selected_model"]:
        raise ValueError("O modelo selecionado não lidera o ranking.")

    if final["selection_ranking"] != selection["ranking"]:
        raise ValueError("Ranking de avaliação incompatível.")

    if set(final["test_metrics"]) != set(candidates):
        raise ValueError("Resultados finais incompatíveis.")

    multiplier = selection["decision_policy"]["draw_multiplier"]

    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Política de decisão inválida.")

    if final["decision_policy"]["draw_multiplier"] != multiplier:
        raise ValueError("Políticas de decisão incompatíveis.")

    return selection, final


def candidate_specs(
    candidates: dict,
    names: list[str],
) -> dict:
    """Organiza os candidatos solicitados e suas dependências."""

    ordered = {}
    visiting = set()

    def visit(name: str) -> None:
        if name in ordered:
            return

        if name in visiting:
            raise ValueError("Dependência circular entre candidatos.")

        if name not in candidates:
            raise ValueError(f"Modelo desconhecido: {name}")

        visiting.add(name)

        spec = candidates[name]
        kind = spec["kind"]

        if kind == "ensemble":
            if not spec["members"]:
                raise ValueError("Ensemble sem classificadores.")

            for member in spec["members"]:
                visit(member)

        elif kind == "temperature":
            visit(spec["base"])

        elif kind not in ("ml", "dl"):
            raise ValueError(f"Tipo de candidato desconhecido: {kind}")

        visiting.remove(name)
        ordered[name] = spec

    for name in names:
        visit(name)

    return ordered


def predict_match(
    snapshot: MatchSnapshot,
    selection: dict,
    names: list[str],
    models_dir: Path = MODELS_DIR,
) -> dict[str, PredictionResult]:
    """Realiza previsões sem treinar ou modificar os classificadores."""

    if not names:
        raise ValueError("Selecione pelo menos um modelo.")

    specs = candidate_specs(
        selection["candidates"],
        names,
    )

    predictions = predict_candidates(
        specs,
        snapshot,
        models_dir,
    )

    selected_model = selection["selected_model"]

    multiplier = selection["decision_policy"]["draw_multiplier"]

    results = {}

    for name in names:
        values = validate_probabilities(
            predictions[name],
            expected_rows=1,
        )

        probabilities = values[0]

        most_likely_class = int(CLASS_IDS[int(np.argmax(probabilities))])

        adjusted_class = None

        # A política alternativa foi validada somente
        # para o modelo principal.
        if name == selected_model:
            adjusted_class = int(
                classify_with_draw_multiplier(
                    values,
                    multiplier,
                )[0]
            )

        results[name] = PredictionResult(
            model=name,
            probabilities={
                target: float(probabilities[index]) for index, target in enumerate(CLASS_IDS)
            },
            most_likely_class=most_likely_class,
            adjusted_class=adjusted_class,
        )

    return results


def prediction_rows(
    results: dict[str, PredictionResult],
) -> list[dict]:
    """Organiza as probabilidades para tabelas e gráficos."""

    return [
        {
            "Modelo": model_label(name),
            "Resultado": CLASS_LABELS[target],
            "Probabilidade": probability,
        }
        for name, result in results.items()
        for target, probability in result.probabilities.items()
    ]
