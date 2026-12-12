"""Prepare and audit the French MLSUM corpus for the Sujet 5 project.

The source data is restricted to non-commercial research. This script creates
local experiment files only and does not publish article texts.
"""

from __future__ import annotations

import argparse
import json
import random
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


def stream_records(source: str | Path):
    source_text = str(source)
    if isinstance(source, Path) or not source_text.startswith(("http://", "https://")):
        with Path(source).open(encoding="utf-8") as data_file:
            for line in data_file:
                if line.strip():
                    yield json.loads(line)
        return

    request = Request(source_text, headers={"User-Agent": "Sujet5-academic-corpus/1.0"})
    with urlopen(request, timeout=120) as response:
        for line in response:
            if line.strip():
                yield json.loads(line)


def prepare(
    source: str | Path,
    max_per_class: int,
    project_root: Path,
    selected_topics: list[str] | None = None,
) -> dict:
    records_by_topic = {}
    seen_titles = set()
    raw_topic_counts = Counter()
    cleaned_topic_counts = Counter()
    rng = random.Random(SEED)

    for article in stream_records(source):
        topic = article.get("topic")
        title = normalise_title(article.get("title"))
        if not title or not topic:
            continue
        topic = str(topic).strip().casefold()
        raw_topic_counts[topic] += 1
        key = title_key(title)
        if not key or key in seen_titles or topic == "inconnu":
            continue
        seen_titles.add(key)
        cleaned_topic_counts[topic] += 1
        count = cleaned_topic_counts[topic]
        sample = records_by_topic.setdefault(topic, [])
        record = {
            "title": title,
            "topic": topic,
            "date": article.get("date"),
            "url": article.get("url"),
            "_title_key": key,
        }
        if len(sample) < max_per_class:
            sample.append(record)
        else:
            replacement = rng.randrange(count)
            if replacement < max_per_class:
                sample[replacement] = record

    top_topics = (
        selected_topics
        if selected_topics
        else [topic for topic, _ in raw_topic_counts.most_common(4)]
    )
    df = pd.DataFrame.from_records(
        record
        for topic in top_topics
        for record in records_by_topic.get(topic, [])
    )
    if df.empty:
        raise ValueError(f"No usable records found for selected themes: {top_topics}")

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
            "location": str(source),
            "license": "Research only / non-commercial; publishers retain underlying rights",
        },
        "counts": {
            "raw_records_with_title_and_topic": sum(raw_topic_counts.values()),
            "after_cleaning_and_deduplication": sum(cleaned_topic_counts.values()),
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
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Local MLSUM JSONL file or smaller JSONL extract; avoids downloading",
    )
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
    source = args.input_file if args.input_file else args.url
    report = prepare(
        source,
        args.max_per_class,
        args.project_root,
        [topic.casefold() for topic in args.topics],
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
