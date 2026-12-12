"""Prepare and audit the French MLSUM corpus for the Sujet 5 project.

The source data is restricted to non-commercial research. This script creates
local experiment files only and does not publish article texts.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_URL = (
    "https://gitlab.lip6.fr/scialom/mlsum_data/-/raw/master/MLSUM/"
    "fr_train.jsonl?inline=false"
)
SEED = 42


def normalise_title(title: object) -> str:
    if title is None or pd.isna(title):
        return ""
    title = unicodedata.normalize("NFKC", str(title))
    title = re.sub(r"[\r\n\t\x0b\x0c]+", " ", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()


def title_key(title: object) -> str:
    title = normalise_title(title).casefold()
    title = re.sub(r"[^\w]+", " ", title, flags=re.UNICODE)
    return re.sub(r"\s+", " ", title).strip()


def stream_records(url: str):
    request = Request(url, headers={"User-Agent": "Sujet5-academic-corpus/1.0"})
    with urlopen(request, timeout=120) as response:
        for line in response:
            if line.strip():
                yield json.loads(line)


def prepare(
    url: str,
    max_per_class: int,
    project_root: Path,
    selected_topics: list[str] | None = None,
) -> dict:
    records = []
    raw_topic_counts = Counter()

    for article in stream_records(url):
        topic = article.get("topic")
        title = normalise_title(article.get("title"))
        if not title or not topic:
            continue
        topic = str(topic).strip().casefold()
        raw_topic_counts[topic] += 1
        records.append(
            {
                "title": title,
                "topic": topic,
                "date": article.get("date"),
                "url": article.get("url"),
            }
        )

    df = pd.DataFrame.from_records(records)
    initial_count = len(df)
    df["_title_key"] = df["title"].map(title_key)
    df = df.drop_duplicates(subset=["title"], keep="first")
    df = df.drop_duplicates(subset=["_title_key"], keep="first")
    df = df[df["topic"].ne("inconnu")]

    top_topics = (
        selected_topics
        if selected_topics
        else [topic for topic, _ in raw_topic_counts.most_common(4)]
    )
    df = df[df["topic"].isin(top_topics)].copy()

    counts = df.groupby("topic").size()
    target = min(max_per_class, int(counts.min()))
    if target < 2:
        raise ValueError("At least two examples per selected class are required")

    balanced = (
        df.groupby("topic", group_keys=False)
        .sample(n=target, random_state=SEED)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )

    train, temporary = train_test_split(
        balanced,
        test_size=0.30,
        random_state=SEED,
        stratify=balanced["topic"],
    )
    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=SEED,
        stratify=temporary["topic"],
    )

    splits = {"train": train, "validation": validation, "test": test}
    processed = project_root / "data" / "processed"
    raw = project_root / "data" / "raw"
    processed.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    corpus_columns = ["title", "topic", "date", "url"]
    balanced[corpus_columns].to_csv(
        processed / "corpus_nettoye.csv",
        index=False,
        encoding="utf-8-sig",
    )
    balanced[corpus_columns].to_csv(
        raw / "corpus_initial.csv",
        index=False,
        encoding="utf-8-sig",
    )
    for name, frame in splits.items():
        frame[corpus_columns].to_csv(
            processed / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    train_keys = set(train["_title_key"])
    validation_keys = set(validation["_title_key"])
    test_keys = set(test["_title_key"])
    report = {
        "seed": SEED,
        "source": {
            "name": "MLSUM",
            "configuration": "fr",
            "url": url,
            "license": "Research only / non-commercial; publishers retain underlying rights",
        },
        "counts": {
            "raw_records_with_title_and_topic": initial_count,
            "after_cleaning_and_deduplication": len(df),
            "balanced_corpus": len(balanced),
            "selected_topics": top_topics,
            "target_per_class": target,
        },
        "class_counts": {
            name: frame["topic"].value_counts().sort_index().to_dict()
            for name, frame in {"balanced": balanced, **splits}.items()
        },
        "split_sizes": {name: len(frame) for name, frame in splits.items()},
        "duplicate_intersections": {
            "train_validation": len(train_keys & validation_keys),
            "train_test": len(train_keys & test_keys),
            "validation_test": len(validation_keys & test_keys),
        },
    }
    (processed / "corpus_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--max-per-class", type=int, default=500)
    parser.add_argument(
        "--topics",
        nargs="+",
        default=["culture", "economie", "politique", "sport"],
        help="Four clearly distinct themes retained for this experiment",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    report = prepare(
        args.url,
        args.max_per_class,
        args.project_root,
        [topic.casefold() for topic in args.topics],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
