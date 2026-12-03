"""Treinamento e seleção dos modelos tradicionais de Machine Learning."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from football_predict.config import (
    FEATURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from football_predict.feature_engineering import FEATURE_COLUMNS
from football_predict.model_data import (
    CLASS_IDS,
    ModelSplit,
    load_training_data,
)
from football_predict.model_metrics import evaluate_model

ML_MODELS_DIR = MODELS_DIR / "ml"

ML_REPORT_PATH = REPORTS_DIR / "ml" / "validation_results.json"

SELECTION_METRIC = "log_loss"

CANDIDATE_PARAMETERS = {
    "dummy_most_frequent": ({"strategy": "most_frequent"},),
    "dummy_prior": ({"strategy": "prior"},),
    "logistic_regression": (
        {"C": 0.1},
        {"C": 1.0},
    ),
    "decision_tree": (
        {"max_depth": 3},
        {"max_depth": 5},
    ),
    "random_forest": (
        {"max_depth": 5},
        {"max_depth": 10},
    ),
    "xgboost": (
        {"max_depth": 2},
        {"max_depth": 3},
    ),
}


def build_model(
    name: str,
    parameters: dict,
) -> Pipeline:
    """Constrói um pipeline de classificação ainda não treinado."""

    if name in (
        "dummy_most_frequent",
        "dummy_prior",
    ):
        classifier = DummyClassifier(
            random_state=RANDOM_STATE,
            **parameters,
        )

    elif name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
            **parameters,
        )

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )

    elif name == "decision_tree":
        classifier = DecisionTreeClassifier(
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            **parameters,
        )

    elif name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            n_jobs=1,
            random_state=RANDOM_STATE,
            **parameters,
        )

    elif name == "xgboost":
        classifier = XGBClassifier(
            objective="multi:softprob",
            num_class=len(CLASS_IDS),
            eval_metric="mlogloss",
            n_estimators=200,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=1,
            random_state=RANDOM_STATE,
            **parameters,
        )

    else:
        raise ValueError(f"Modelo desconhecido: {name}")

    return Pipeline(
        [
            ("classifier", classifier),
        ]
    )


def describe_split(
    split: ModelSplit,
) -> dict:
    """Registra a identificação e o período dos dados utilizados."""

    return {
        "matches": len(split.X),
        "sha256": split.sha256,
        "first_season": int(split.metadata["season"].min()),
        "last_season": int(split.metadata["season"].max()),
        "first_date": split.metadata["date"].min().strftime("%Y-%m-%d"),
        "last_date": split.metadata["date"].max().strftime("%Y-%m-%d"),
    }


def train_models(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = ML_MODELS_DIR,
    report_path: Path = ML_REPORT_PATH,
) -> dict:
    """Treina os candidatos e seleciona os modelos pela validação."""

    data = load_training_data(features_dir)

    models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    for name, parameter_options in CANDIDATE_PARAMETERS.items():
        print(f"Treinando: {name}")

        candidates = []

        best_model = None
        best_parameters = None
        best_metrics = None
        best_score = float("inf")

        for parameters in parameter_options:
            model = build_model(
                name,
                parameters,
            )

            model.fit(
                data.train.X,
                data.train.y,
            )

            metrics = evaluate_model(
                model,
                data.validation.X,
                data.validation.y,
            )

            score = metrics[SELECTION_METRIC]

            candidates.append(
                {
                    "parameters": parameters.copy(),
                    "validation_metrics": metrics,
                }
            )

            print(f"  Configuração {parameters}: Log Loss = {score:.4f}")

            if score < best_score:
                best_score = score
                best_model = model
                best_parameters = parameters.copy()
                best_metrics = metrics

        if best_model is None:
            raise RuntimeError(f"Nenhum candidato válido para {name}.")

        training_metrics = evaluate_model(
            best_model,
            data.train.X,
            data.train.y,
        )

        artifact_path = models_dir / f"{name}.joblib"

        joblib.dump(
            best_model,
            artifact_path,
            compress=3,
        )

        results[name] = {
            "selected_parameters": best_parameters,
            "training_metrics": training_metrics,
            "validation_metrics": best_metrics,
            "candidates": candidates,
            "artifact": {
                "file": artifact_path.name,
                "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
            },
        }

    ranking = sorted(
        results,
        key=lambda name: (
            results[name]["validation_metrics"][SELECTION_METRIC],
            name,
        ),
    )

    best_name = ranking[0]

    baseline_loss = results["dummy_prior"]["validation_metrics"][SELECTION_METRIC]

    best_loss = results[best_name]["validation_metrics"][SELECTION_METRIC]

    report = {
        "schema_version": 1,
        "evaluation_split": "validation",
        "selection_metric": SELECTION_METRIC,
        "selection_direction": "minimize",
        "random_state": RANDOM_STATE,
        "class_ids": list(CLASS_IDS),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": len(FEATURE_COLUMNS),
        "library_versions": {
            package: version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
            )
        },
        "data": {
            "train": describe_split(data.train),
            "validation": describe_split(data.validation),
        },
        "models": results,
        "ranking": ranking,
        "best_model": best_name,
        "baseline_comparison": {
            "baseline": "dummy_prior",
            "baseline_log_loss": baseline_loss,
            "best_log_loss": best_loss,
            "improvement": baseline_loss - best_loss,
        },
        "test_used": False,
    }

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return report


def main() -> None:
    """Executa os experimentos pela linha de comando."""

    report = train_models()

    print("\nTreinamento concluído.")

    print("\nRanking no conjunto de validação:")

    for position, name in enumerate(
        report["ranking"],
        start=1,
    ):
        metrics = report["models"][name]["validation_metrics"]

        print(
            f"{position}. {name}: "
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"F1 Macro={metrics['f1_macro']:.4f} | "
            f"Log Loss={metrics['log_loss']:.4f}"
        )

    print(f"\nMelhor modelo: {report['best_model']}")

    print(f"Modelos disponíveis em: {ML_MODELS_DIR}")
    print(f"Relatório disponível em: {ML_REPORT_PATH}")


if __name__ == "__main__":
    main()
