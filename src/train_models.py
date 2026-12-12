"""Train, compare and evaluate two title-classification models."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42
TRAIN_CAP_PER_CLASS = 10_000


def build_models() -> dict[str, Pipeline]:
    def vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=20_000,
            min_df=2,
            sublinear_tf=True,
        )

    return {
        "tfidf_logistic_regression": Pipeline(
            [
                ("tfidf", vectorizer()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "tfidf_mlp": Pipeline(
            [
                ("tfidf", vectorizer()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        solver="adam",
                        max_iter=50,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=5,
                        batch_size=128,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def load_experiment_data(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    files = [
        "train_clean.parquet",
        "validation_selected.parquet",
        "test_selected.parquet",
    ]
    frames = [pd.read_parquet(data_dir / name) for name in files]
    for split_name, frame in zip(("train", "validation", "test"), frames):
        if not {"title", "topic"}.issubset(frame.columns):
            raise ValueError(f"{split_name} doit contenir title et topic")
        if frame["title"].isna().any() or frame["topic"].isna().any():
            raise ValueError(f"{split_name} contient des titres ou étiquettes manquants")
    classes_path = data_dir / "classes.json"
    if classes_path.is_file():
        classes = json.loads(classes_path.read_text(encoding="utf-8"))["classes"]
    else:
        classes = sorted(frames[0]["topic"].dropna().astype(str).unique())
    if len(classes) != 4:
        raise ValueError(f"Le train doit contenir exactement quatre classes, trouvé : {classes}")
    for split_name, frame in zip(("train", "validation", "test"), frames):
        if set(frame["topic"].unique()) != set(classes):
            raise ValueError(f"{split_name} ne contient pas les mêmes classes que train : {classes}")
    return (*frames, classes)


def cap_training_set(train: pd.DataFrame, max_per_class: int) -> pd.DataFrame:
    if max_per_class < 1:
        raise ValueError("max_per_class doit être strictement positif")
    sampled = (
        train.groupby("topic", group_keys=False)
        .sample(n=min(max_per_class, int(train["topic"].value_counts().min())),
                random_state=SEED)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
    return sampled


def score_model(model: Pipeline, frame: pd.DataFrame, classes: list[str]) -> dict:
    truth = frame["topic"]
    predicted = model.predict(frame["title"])
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "f1_macro": float(f1_score(truth, predicted, labels=classes, average="macro")),
        "classification_report": classification_report(
            truth,
            predicted,
            labels=classes,
            output_dict=True,
            zero_division=0,
        ),
        "predictions": predicted,
    }


def plot_mlp_learning_curve(model: Pipeline, output_dir: Path) -> None:
    classifier = model.named_steps["classifier"]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(classifier.loss_curve_, label="Perte d'entraînement")
    if classifier.validation_scores_ is not None and len(classifier.validation_scores_):
        axis.plot(
            classifier.validation_scores_,
            label="Exactitude de validation interne",
        )
    axis.set(title="Courbes d'apprentissage du MLP", xlabel="Itération", ylabel="Score")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mlp_learning_curves.png", dpi=160)
    plt.close(fig)


def plot_model_comparison(model_results: dict, output_dir: Path) -> None:
    names = list(model_results)
    labels = ["Régression logistique TF-IDF", "MLP TF-IDF"]
    metrics = ["validation_accuracy", "validation_f1_macro"]
    x = range(len(names))
    width = 0.35
    fig, axis = plt.subplots(figsize=(8, 5))
    for offset, metric in enumerate(metrics):
        axis.bar(
            [position + (offset - 0.5) * width for position in x],
            [model_results[name][metric] for name in names],
            width,
            label=metric.replace("validation_", "").replace("_", " "),
        )
    axis.set(
        xticks=list(x),
        xticklabels=labels,
        ylim=(0, 1),
        ylabel="Score",
        title="Comparaison des modèles sur validation",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_validation.png", dpi=160)
    plt.close(fig)


def train_and_evaluate(
    data_dir: Path = DATA_DIR,
    model_dir: Path = MODEL_DIR,
    output_dir: Path = OUTPUT_DIR,
    max_per_class: int = TRAIN_CAP_PER_CLASS,
) -> dict:
    train, validation, test, classes = load_experiment_data(data_dir)
    source_path = data_dir / "dataset_source.json"
    data_source = (
        json.loads(source_path.read_text(encoding="utf-8"))
        if source_path.is_file()
        else {"dataset": "unknown", "provenance_available": False}
    )
    train = cap_training_set(train, max_per_class)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_results = {}
    trained = {}
    for name, model in build_models().items():
        started = time.perf_counter()
        model.fit(train["title"], train["topic"])
        elapsed = time.perf_counter() - started
        validation_scores = score_model(model, validation, classes)
        model_results[name] = {
            "training_rows": len(train),
            "training_seconds": round(elapsed, 2),
            "validation_accuracy": validation_scores["accuracy"],
            "validation_f1_macro": validation_scores["f1_macro"],
            "validation_report": validation_scores["classification_report"],
        }
        trained[name] = model

    plot_model_comparison(model_results, output_dir)
    selected_name = max(
        model_results,
        key=lambda name: model_results[name]["validation_f1_macro"],
    )
    selected_model = trained[selected_name]
    test_scores = score_model(selected_model, test, classes)
    test_predictions = test_scores.pop("predictions")
    model_results[selected_name]["test"] = test_scores
    joblib.dump(selected_model, model_dir / "classifier_pipeline.joblib")

    prediction_frame = pd.DataFrame(
        {
            "title": test["title"].to_numpy(),
            "theme_reel": test["topic"].to_numpy(),
            "theme_predit": test_predictions,
        }
    )
    prediction_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    errors = prediction_frame[
        prediction_frame["theme_reel"] != prediction_frame["theme_predit"]
    ].copy()
    errors.to_csv(output_dir / "test_errors.csv", index=False)
    model_results[selected_name]["test"]["error_count"] = int(len(errors))
    model_results[selected_name]["test"]["error_rate"] = (
        float(len(errors) / len(test)) if len(test) else 0.0
    )
    correct_title_lengths = prediction_frame.loc[
        prediction_frame["theme_reel"] == prediction_frame["theme_predit"],
        "title",
    ].str.len()
    model_results[selected_name]["test"]["mean_title_length_correct"] = (
        float(correct_title_lengths.mean()) if len(correct_title_lengths) else 0.0
    )
    model_results[selected_name]["test"]["mean_title_length_errors"] = (
        float(errors["title"].str.len().mean()) if len(errors) else 0.0
    )
    matrix = confusion_matrix(test["topic"], test_predictions, labels=classes)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
        output_dir / "test_confusion_matrix.csv",
        index_label="theme_reel",
    )

    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Thème prédit",
        ylabel="Thème réel",
        title=f"Matrice de confusion — {selected_name}",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for row in range(len(classes)):
        for col in range(len(classes)):
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    if selected_name == "tfidf_mlp":
        plot_mlp_learning_curve(selected_model, output_dir)
    elif "tfidf_mlp" in trained:
        plot_mlp_learning_curve(trained["tfidf_mlp"], output_dir)

    results = {
        "data_source": data_source,
        "seed": SEED,
        "train_cap_per_class": max_per_class,
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "class_counts": {
            split_name: {
                str(label): int(count)
                for label, count in frame["topic"].value_counts().sort_index().items()
            }
            for split_name, frame in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            )
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "selection_metric": "validation_f1_macro",
        "classes": classes,
        "label2id": {label: index for index, label in enumerate(classes)},
        "id2label": {str(index): label for index, label in enumerate(classes)},
        "selected_model": selected_name,
        "models": model_results,
    }
    result_path = output_dir / "evaluation_results.json"
    result_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if data_source.get("synthetic"):
        print(
            "ATTENTION : résultats obtenus sur des données synthétiques; "
            "ils ne représentent pas les performances MLSUM."
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=TRAIN_CAP_PER_CLASS,
        help="Cap reproductible par classe pour accélérer l'entraînement.",
    )
    args = parser.parse_args()
    train_and_evaluate(
        args.data_dir,
        args.model_dir,
        args.output_dir,
        args.max_per_class,
    )


if __name__ == "__main__":
    main()
