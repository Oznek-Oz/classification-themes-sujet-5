"""Clean MLSUM splits and prepare leakage-free, balanced training data."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "mlsum_fr_light"
PROCESSED = ROOT / "data" / "processed"
METADATA = ROOT / "data" / "metadata"
CLASS_COUNT = 4
SEED = 42
COLUMNS = ["title", "topic"]
SPLIT_NAMES = ("train", "validation", "test")


def clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", value).strip()


def title_key(value: object) -> str:
    return clean_text(value).casefold()


def load_split(name: str, raw_dir: Path = RAW) -> pd.DataFrame:
    files = sorted(raw_dir.glob(f"{name}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier {name}_*.parquet dans {raw_dir}")
    frames = [pd.read_parquet(file, columns=COLUMNS) for file in files]
    return pd.concat(frames, ignore_index=True)


def select_top_topics(train: pd.DataFrame, count: int = CLASS_COUNT) -> tuple[list[str], dict]:
    topics = train["topic"].fillna("").astype(str).str.strip().str.casefold()
    topics = topics[topics.ne("") & topics.ne("inconnu")]
    counts = topics.value_counts()
    if len(counts) < count:
        raise ValueError(f"Moins de {count} thèmes valides dans le split train")
    selected = counts.head(count)
    return selected.index.tolist(), {
        str(topic): int(value) for topic, value in selected.items()
    }


def clean_splits(
    raw_splits: dict[str, pd.DataFrame],
    classes: list[str],
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Filter labels, normalize text and remove duplicate/conflicting headlines."""
    filtered: dict[str, pd.DataFrame] = {}
    before_counts = {}
    for split_name in SPLIT_NAMES:
        frame = raw_splits[split_name].copy()
        before_counts[split_name] = len(frame)
        frame["title"] = frame["title"].map(clean_text)
        frame["topic"] = (
            frame["topic"].fillna("").astype(str).str.strip().str.casefold()
        )
        frame = frame[
            frame["topic"].isin(classes) & frame["title"].ne("")
        ].copy()
        frame["_title_key"] = frame["title"].map(title_key)
        frame["_split"] = split_name
        filtered[split_name] = frame

    combined = pd.concat(
        [filtered[name] for name in SPLIT_NAMES],
        ignore_index=True,
    )
    labels_per_title = combined.groupby("_title_key")["topic"].nunique()
    conflicting_keys = set(labels_per_title[labels_per_title > 1].index)
    ambiguous = combined[combined["_title_key"].isin(conflicting_keys)].copy()
    combined = combined[~combined["_title_key"].isin(conflicting_keys)].copy()

    # Keep one occurrence globally; split order gives train priority over validation/test.
    rows_before_deduplication = len(combined)
    combined = combined.drop_duplicates(subset="_title_key", keep="first")
    duplicate_rows_removed = rows_before_deduplication - len(combined)
    cleaned = {
        split_name: combined[combined["_split"].eq(split_name)].copy()
        for split_name in SPLIT_NAMES
    }

    report = {
        "raw_rows": before_counts,
        "selected_nonempty_rows": {
            name: int(len(filtered[name])) for name in SPLIT_NAMES
        },
        "conflicting_title_keys_removed": int(len(conflicting_keys)),
        "ambiguous_rows_isolated": int(len(ambiguous)),
        "cleaned_unique_rows": {
            name: int(len(cleaned[name])) for name in SPLIT_NAMES
        },
        "duplicate_titles_removed_globally": int(duplicate_rows_removed),
    }
    return cleaned, report


def balance_train(
    train: pd.DataFrame,
    classes: list[str],
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict]:
    counts = train["topic"].value_counts()
    missing = sorted(set(classes) - set(counts.index))
    if missing:
        raise ValueError(f"Classes absentes du train : {missing}")
    target = int(counts.min())
    balanced = (
        train.groupby("topic", group_keys=False)
        .sample(n=target, random_state=seed)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return balanced, {
        "method": "reproducible majority-class undersampling",
        "seed": seed,
        "target_per_class": target,
        "before": {str(k): int(v) for k, v in counts.sort_index().items()},
        "after": {
            str(k): int(v)
            for k, v in balanced["topic"].value_counts().sort_index().items()
        },
    }


def save_parquet(frame: pd.DataFrame, path: Path) -> None:
    frame.drop(columns=["_title_key", "_split"], errors="ignore").to_parquet(
        path,
        index=False,
    )


def prepare(raw_dir: Path = RAW, output_dir: Path = PROCESSED) -> dict:
    raw_splits = {name: load_split(name, raw_dir) for name in SPLIT_NAMES}
    classes, top_topic_counts = select_top_topics(raw_splits["train"])
    cleaned, cleaning_report = clean_splits(raw_splits, classes)
    balanced_train, balance_report = balance_train(cleaned["train"], classes)
    manifest_path = raw_dir / "dataset_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    source = (
        {
            "dataset": manifest["dataset_name"],
            "synthetic": True,
            "description": manifest["source"],
            "usage": manifest["purpose"],
            "warning": manifest["warning"],
        }
        if manifest and manifest.get("synthetic")
        else {
            "dataset": "reciTAL/mlsum",
            "configuration": "fr",
            "license": (
                "Non-commercial research only; underlying article rights remain "
                "with the original publishers. Do not redistribute corpus text."
            ),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    class_mapping = {
        "classes": classes,
        "label2id": {label: index for index, label in enumerate(classes)},
        "id2label": {str(index): label for index, label in enumerate(classes)},
    }
    (output_dir / "classes.json").write_text(
        json.dumps(class_mapping, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "dataset_source.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_parquet(balanced_train, output_dir / "train_clean.parquet")
    save_parquet(cleaned["validation"], output_dir / "validation_selected.parquet")
    save_parquet(cleaned["test"], output_dir / "test_selected.parquet")
    save_parquet(
        pd.concat(
            [cleaned[name] for name in SPLIT_NAMES],
            ignore_index=True,
        ),
        output_dir / "corpus_cleaned.parquet",
    )

    report = {
        "acquisition_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "classes": classes,
        "label2id": {label: index for index, label in enumerate(classes)},
        "id2label": {str(index): label for index, label in enumerate(classes)},
        "seed": SEED,
        "top_topic_counts_from_raw_train": top_topic_counts,
        "text_field": "title",
        "normalization": (
            "Unicode NFKC and whitespace normalization; case, accents and "
            "punctuation preserved in text; case-folded title key for deduplication."
        ),
        "cleaning": cleaning_report,
        "train_balance": balance_report,
        "split_class_counts": {
            name: {
                str(k): int(v)
                for k, v in frame["topic"].value_counts().sort_index().items()
            }
            for name, frame in {
                "train": balanced_train,
                "validation": cleaned["validation"],
                "test": cleaned["test"],
            }.items()
        },
        "generated_files": [
            "classes.json",
            "dataset_source.json",
            "train_clean.parquet",
            "validation_selected.parquet",
            "test_selected.parquet",
            "corpus_cleaned.parquet",
        ],
    }
    (METADATA / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    report = prepare()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
