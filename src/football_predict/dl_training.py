"""Construção, treinamento e avaliação das redes neurais."""

import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from football_predict.config import (
    FEATURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    REPORTS_DIR,
    SEQUENCE_LENGTH,
)
from football_predict.dl_data import (
    DeepLearningSplit,
    load_deep_learning_data,
)
from football_predict.feature_engineering import (
    FEATURE_COLUMNS,
    SEQUENCE_COLUMNS,
)
from football_predict.ml_training import describe_split
from football_predict.model_data import CLASS_IDS
from football_predict.model_metrics import calculate_metrics

DL_MODELS_DIR = MODELS_DIR / "dl"
DL_REPORT_PATH = REPORTS_DIR / "dl" / "validation_results.json"
TENSORBOARD_DIR = PROJECT_ROOT / "logs" / "tensorboard"

MODEL_NAMES = ("mlp", "lstm", "hybrid_lstm")

MAX_EPOCHS = 60
BATCH_SIZE = 64
PATIENCE = 8
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.2
L2_FACTOR = 0.0001

SELECTION_METRIC = "log_loss"


def dense_block(inputs, units: int):
    """Aplica uma camada densa regularizada."""

    output = keras.layers.Dense(
        units,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(L2_FACTOR),
    )(inputs)

    return keras.layers.Dropout(DROPOUT_RATE)(output)


def build_model(
    name: str,
    train: DeepLearningSplit,
) -> keras.Model:
    """Constrói uma arquitetura utilizando somente dados de treinamento."""

    if name not in MODEL_NAMES:
        raise ValueError(f"Arquitetura desconhecida: {name}")

    inputs = {}
    branches = []

    if name in ("mlp", "hybrid_lstm"):
        tabular = keras.Input(
            shape=(len(FEATURE_COLUMNS),),
            name="tabular",
            dtype="float32",
        )

        values = train.tabular.X.to_numpy(dtype=np.float64)

        normalizer = keras.layers.Normalization(
            axis=-1,
            mean=values.mean(axis=0).tolist(),
            variance=values.var(axis=0).tolist(),
            name="tabular_normalization",
        )

        normalized = normalizer(tabular)

        units = 64 if name == "mlp" else 32

        tabular_features = dense_block(normalized, units)

        inputs["tabular"] = tabular
        branches.append(tabular_features)

    if name in ("lstm", "hybrid_lstm"):
        sequence_shape = (
            SEQUENCE_LENGTH,
            len(SEQUENCE_COLUMNS),
        )

        # Desabilita a implementação cuDNN para aceitar inclusive
        # sequências sem nenhuma partida histórica disponível.
        encoder = keras.layers.LSTM(
            32,
            kernel_regularizer=keras.regularizers.l2(L2_FACTOR),
            use_cudnn=False,
            name="shared_lstm",
        )

        for side in ("home", "away"):
            sequence = keras.Input(
                shape=sequence_shape,
                name=f"{side}_sequence",
                dtype="float32",
            )

            mask = keras.Input(
                shape=(SEQUENCE_LENGTH,),
                name=f"{side}_mask",
                dtype="bool",
            )

            encoded = encoder(sequence, mask=mask)

            inputs[f"{side}_sequence"] = sequence
            inputs[f"{side}_mask"] = mask

            branches.append(encoded)

    if len(branches) == 1:
        combined = branches[0]
    else:
        combined = keras.layers.Concatenate()(branches)

    hidden = dense_block(combined, 32)

    probabilities = keras.layers.Dense(
        len(CLASS_IDS),
        activation="softmax",
        name="probabilities",
    )(hidden)

    model = keras.Model(
        inputs=inputs,
        outputs=probabilities,
        name=name,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(
                name="accuracy",
            ),
            keras.metrics.SparseCategoricalCrossentropy(
                name="crossentropy",
            ),
        ],
        jit_compile=False,
    )

    return model


def make_dataset(
    split: DeepLearningSplit,
    model_name: str,
    batch_size: int,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """Cria um dataset em lotes para treinamento ou validação."""

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            split.inputs_for(model_name),
            split.y,
        )
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(split.y),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=True,
        )

    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1

    return dataset.batch(batch_size).with_options(options)


def evaluate_network(
    model: keras.Model,
    split: DeepLearningSplit,
    model_name: str,
) -> dict:
    """Avalia a rede utilizando as métricas compartilhadas."""

    probabilities = model(
        split.inputs_for(model_name),
        training=False,
    ).numpy()

    return calculate_metrics(
        split.y,
        probabilities,
    )


def train_deep_learning_models(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = DL_MODELS_DIR,
    report_path: Path = DL_REPORT_PATH,
    logs_dir: Path = TENSORBOARD_DIR,
    epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    patience: int = PATIENCE,
    verbose: int = 2,
) -> dict:
    """Treina as arquiteturas sem utilizar o conjunto de teste."""

    if epochs < 1 or batch_size < 1 or patience < 0:
        raise ValueError("Configuração de treinamento inválida.")

    data = load_deep_learning_data(features_dir)

    models_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    tf.config.experimental.enable_op_determinism()

    results = {}

    for name in MODEL_NAMES:
        print(f"\nTreinando rede neural: {name}")

        keras.backend.clear_session()
        keras.utils.set_random_seed(RANDOM_STATE)

        model = build_model(name, data.train)

        training_dataset = make_dataset(
            data.train,
            name,
            batch_size,
            shuffle=True,
        )

        validation_dataset = make_dataset(
            data.validation,
            name,
            batch_size,
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_crossentropy",
                mode="min",
                patience=patience,
                restore_best_weights=True,
            ),
            keras.callbacks.TerminateOnNaN(),
            keras.callbacks.TensorBoard(
                log_dir=str(logs_dir / run_id / name),
                histogram_freq=0,
            ),
        ]

        history = model.fit(
            training_dataset,
            validation_data=validation_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=verbose,
        )

        curves = {
            key: [float(value) for value in values] for key, values in history.history.items()
        }

        if not all(np.isfinite(values).all() for values in curves.values()):
            raise RuntimeError(f"Treinamento não finito: {name}")

        best_epoch = int(np.argmin(curves["val_crossentropy"])) + 1

        training_metrics = evaluate_network(
            model,
            data.train,
            name,
        )

        validation_metrics = evaluate_network(
            model,
            data.validation,
            name,
        )

        artifact_path = models_dir / f"{name}.keras"

        model.save(artifact_path)

        results[name] = {
            "parameters": model.count_params(),
            "epochs_trained": len(curves["loss"]),
            "best_epoch": best_epoch,
            "history": curves,
            "training_metrics": training_metrics,
            "validation_metrics": validation_metrics,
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

    report = {
        "schema_version": 1,
        "evaluation_split": "validation",
        "selection_metric": SELECTION_METRIC,
        "selection_direction": "minimize",
        "random_state": RANDOM_STATE,
        "class_ids": list(CLASS_IDS),
        "feature_columns": list(FEATURE_COLUMNS),
        "sequence_columns": list(SEQUENCE_COLUMNS),
        "sequence_length": SEQUENCE_LENGTH,
        "configuration": {
            "epochs": epochs,
            "batch_size": batch_size,
            "patience": patience,
            "learning_rate": LEARNING_RATE,
            "dropout": DROPOUT_RATE,
            "l2": L2_FACTOR,
        },
        "library_versions": {
            package: version(package)
            for package in (
                "tensorflow",
                "keras",
                "tensorboard",
                "numpy",
                "pandas",
                "scikit-learn",
            )
        },
        "data": {
            "train": {
                **describe_split(data.train.tabular),
                "sequence_sha256": data.train.sequence_sha256,
            },
            "validation": {
                **describe_split(data.validation.tabular),
                "sequence_sha256": data.validation.sequence_sha256,
            },
        },
        "models": results,
        "ranking": ranking,
        "best_model": ranking[0],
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
    """Executa os experimentos de Deep Learning."""

    report = train_deep_learning_models()

    print("\nRanking das redes neurais na validação:")

    for position, name in enumerate(report["ranking"], start=1):
        metrics = report["models"][name]["validation_metrics"]

        print(
            f"{position}. {name}: "
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"F1 Macro={metrics['f1_macro']:.4f} | "
            f"Log Loss={metrics['log_loss']:.4f}"
        )

    print(f"\nMelhor rede neural: {report['best_model']}")
    print(f"Modelos disponíveis em: {DL_MODELS_DIR}")
    print(f"Relatório disponível em: {DL_REPORT_PATH}")


if __name__ == "__main__":
    main()
