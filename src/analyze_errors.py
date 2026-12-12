"""Audit cleaned splits, test errors, and simple linguistic proxies."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
METADATA_DIR = ROOT / "data" / "metadata"
TOKEN_PATTERN = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
STOP_WORDS = {
    "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle",
    "en", "et", "il", "la", "le", "les", "leur", "mais", "ne", "ou", "par",
    "pas", "pour", "qui", "sur", "un", "une",
}


def _group_rates(frame: pd.DataFrame, column: str) -> dict:
    grouped = frame.groupby(column, dropna=False)["correct"].agg(["count", "sum"])
    return {
        str(group): {
            "count": int(row["count"]),
            "errors": int(row["count"] - row["sum"]),
            "error_rate": float((row["count"] - row["sum"]) / row["count"]),
        }
        for group, row in grouped.iterrows()
    }


def analyze_predictions(
    test: pd.DataFrame,
    predictions: pd.DataFrame,
    source: dict | None = None,
) -> dict:
    """Compare prediction groups without retaining article text in the report."""
    required = {"title", "topic"}
    prediction_fields = {"theme_reel", "theme_predit"}
    if not required.issubset(test.columns):
        raise ValueError(f"Test data must contain {sorted(required)}")
    if not prediction_fields.issubset(predictions.columns):
        raise ValueError(
            f"Predictions must contain {sorted(prediction_fields)}"
        )
    if len(test) != len(predictions):
        raise ValueError("Test data and predictions must have the same row count")
    if test["topic"].astype(str).tolist() != predictions["theme_reel"].astype(str).tolist():
        raise ValueError("Predictions are not aligned with the test rows")

    frame = pd.DataFrame({
        "truth": test["topic"].astype(str).to_numpy(),
        "predicted": predictions["theme_predit"].astype(str).to_numpy(),
        "title": test["title"].fillna("").astype(str).to_numpy(),
    })
    frame["correct"] = frame["truth"].eq(frame["predicted"])
    frame["title_length_group"] = pd.cut(
        frame["title"].str.len(),
        bins=[-1, 40, 70, float("inf")],
        labels=["0-40", "41-70", "71+"],
    ).astype(str)
    frame["has_digit"] = frame["title"].str.contains(r"\d", regex=True)
    frame["has_quote_or_colon"] = frame["title"].str.contains(
        r"[«»\"':]", regex=True
    )
    frame["has_name_like_capitalization"] = frame["title"].map(
        lambda title: any(
            token[0].isupper()
            for token in TOKEN_PATTERN.findall(title)[1:]
        )
    )
    classes = sorted(set(frame["truth"]) | set(frame["predicted"]))
    errors = frame.loc[~frame["correct"]]
    error_tokens = [
        token.casefold()
        for title in errors["title"]
        for token in TOKEN_PATTERN.findall(title)
        if token.casefold() not in STOP_WORDS and len(token) > 2
    ]
    token_counts = pd.Series(error_tokens, dtype="object").value_counts().head(10)

    return {
        "data_source": source or {"dataset": "unknown"},
        "warning": (
            "Synthetic data supports pipeline checks only; it cannot establish "
            "real-world accuracy or linguistic fairness."
            if (source or {}).get("synthetic")
            else (
                "Heuristic groups are proxies, not demographic attributes or "
                "a complete fairness assessment."
            )
        ),
        "test_size": int(len(frame)),
        "error_count": int(len(errors)),
        "error_rate": float((~frame["correct"]).mean()) if len(frame) else None,
        "classification_report": classification_report(
            frame["truth"],
            frame["predicted"],
            labels=classes,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": {
            "labels": classes,
            "counts": confusion_matrix(
                frame["truth"], frame["predicted"], labels=classes
            ).tolist(),
        },
        "error_rate_by_title_length": _group_rates(frame, "title_length_group"),
        "error_rate_by_linguistic_proxy": {
            "has_digit": _group_rates(frame, "has_digit"),
            "has_quote_or_colon": _group_rates(frame, "has_quote_or_colon"),
            "has_name_like_capitalization": _group_rates(
                frame, "has_name_like_capitalization"
            ),
        },
        "most_common_tokens_in_errors": [
            {"token": str(token), "count": int(count)}
            for token, count in token_counts.items()
        ],
    }


def run_analysis(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    metadata_dir: Path = METADATA_DIR,
) -> dict:
    test = pd.read_parquet(data_dir / "test_selected.parquet")
    predictions = pd.read_csv(output_dir / "test_predictions.csv")
    source_path = data_dir / "dataset_source.json"
    source = (
        json.loads(source_path.read_text(encoding="utf-8"))
        if source_path.is_file()
        else {"dataset": "unknown", "provenance_available": False}
    )
    report = analyze_predictions(test, predictions, source)
    cleaning_path = metadata_dir / "cleaning_report.json"
    if cleaning_path.is_file():
        cleaning = json.loads(cleaning_path.read_text(encoding="utf-8"))
        report["cleaning"] = cleaning["cleaning"]
        report["train_balance"] = cleaning["train_balance"]
        report["split_class_counts"] = cleaning["split_class_counts"]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "error_bias_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_analysis(), ensure_ascii=False, indent=2))
