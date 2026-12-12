"""Corpus and error/bias diagnostics for the Sujet 5 project."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


FRENCH_STOP_WORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l",
    "au", "aux", "et", "ou", "mais", "avec", "sans", "dans", "sur",
    "pour", "par", "est", "sont", "a", "en", "ce", "ces", "son",
    "sa", "ses", "qui", "que", "plus", "pas",
}


def audit_corpus(project_root: Path) -> dict:
    processed = project_root / "data" / "processed"
    corpus = pd.read_csv(processed / "corpus_nettoye.csv")
    result = {"corpus_size": len(corpus)}

    result["balanced"] = (
        corpus["topic"].value_counts().sort_index().to_dict()
    )
    for split_name in ("train", "validation", "test"):
        split = pd.read_csv(processed / f"{split_name}.csv")
        result[f"{split_name}_size"] = len(split)
        result[f"{split_name}_class_counts"] = (
            split["topic"].value_counts().sort_index().to_dict()
        )
        keys = set(split["title"].astype(str).str.strip().str.casefold())
        result[f"{split_name}_unique_titles"] = len(keys)

    train = pd.read_csv(processed / "train.csv")
    validation = pd.read_csv(processed / "validation.csv")
    test = pd.read_csv(processed / "test.csv")
    key_sets = {
        "train": set(train["title"].astype(str).str.strip().str.casefold()),
        "validation": set(validation["title"].astype(str).str.strip().str.casefold()),
        "test": set(test["title"].astype(str).str.strip().str.casefold()),
    }
    result["duplicate_intersections"] = {
        "train_validation": len(key_sets["train"] & key_sets["validation"]),
        "train_test": len(key_sets["train"] & key_sets["test"]),
        "validation_test": len(key_sets["validation"] & key_sets["test"]),
    }

    corpus["title_length"] = corpus["title"].astype(str).str.len()
    result["title_length_by_topic"] = (
        corpus.groupby("topic")["title_length"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
        .to_dict(orient="index")
    )
    result["missing_titles"] = int(corpus["title"].isna().sum())
    result["missing_topics"] = int(corpus["topic"].isna().sum())
    return result


def analyse_predictions(
    validation_csv: Path,
    predictions_csv: Path,
) -> dict:
    data = pd.read_csv(validation_csv)
    predictions = pd.read_csv(predictions_csv)
    if len(data) != len(predictions):
        raise ValueError("Validation and prediction files must have the same length")

    required = {"theme_reel", "theme_predit"}
    if not required.issubset(predictions.columns):
        raise ValueError("Prediction file needs theme_reel and theme_predit")

    data = data.copy()
    data["theme_reel"] = predictions["theme_reel"]
    data["theme_predit"] = predictions["theme_predit"]
    data["correct"] = data["theme_reel"] == data["theme_predit"]
    data["title_length"] = data["title"].astype(str).str.len()
    data["has_person_marker"] = data["title"].astype(str).str.contains(
        r"\b(M\.|Mme|Mr|Mme|Dr|Pr)\b|Sarkozy|Macron|Trump|Obama",
        case=False,
        regex=True,
    )

    errors = data.loc[~data["correct"]]
    confusions = (
        pd.crosstab(data["theme_reel"], data["theme_predit"])
        .to_dict()
    )
    return {
        "validation_size": len(data),
        "error_count": len(errors),
        "error_rate": round(len(errors) / len(data), 4),
        "confusions": confusions,
        "length_correct": data.loc[data["correct"], "title_length"].mean(),
        "length_errors": errors["title_length"].mean(),
        "person_marker_correct": data.loc[data["correct"], "has_person_marker"].mean(),
        "person_marker_errors": errors["has_person_marker"].mean(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()

    result = audit_corpus(args.project_root)
    if args.predictions:
        result["prediction_audit"] = analyse_predictions(
            args.project_root / "data" / "processed" / "validation.csv",
            args.predictions,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
