import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_dataset
from train_models import cap_training_set

TOPICS = ["culture", "economie", "politique", "sport"]


def make_frame(split: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "title": f"  {split} {topic} headline {index}  ",
                "summary": "",
                "topic": topic,
                "date": "2010-01-01",
                "url": f"https://example.test/{split}/{topic}/{index}",
            }
            for topic in TOPICS
            for index in range(8)
        ]
    )


class OnambelePipelineTests(unittest.TestCase):
    def test_selects_top_four_topics_using_train_only_counts(self):
        frame = pd.DataFrame({
            "topic": ["economie"] * 9
            + ["societe"] * 8
            + ["politique"] * 7
            + ["idees"] * 6
            + ["culture"] * 2
            + [None, ""],
        })
        classes, counts = prepare_dataset.select_top_topics(frame)
        self.assertEqual(classes, ["economie", "societe", "politique", "idees"])
        self.assertEqual(counts["economie"], 9)

    def test_cleaning_removes_empty_and_cross_split_duplicate_headlines(self):
        splits = {name: make_frame(name) for name in prepare_dataset.SPLIT_NAMES}
        splits["train"].loc[0, "title"] = "  Headline dupliquée "
        splits["validation"].loc[0, "title"] = "Headline dupliquée"
        splits["train"].loc[1, "title"] = "   "
        cleaned, report = prepare_dataset.clean_splits(splits, TOPICS)
        self.assertIn("Headline dupliquée", cleaned["train"]["title"].tolist())
        self.assertNotIn("Headline dupliquée", cleaned["validation"]["title"].tolist())
        self.assertEqual(report["duplicate_titles_removed_globally"], 1)
        self.assertTrue(all(frame["title"].str.strip().ne("").all() for frame in cleaned.values()))

    def test_conflicting_title_labels_are_removed_from_all_splits(self):
        splits = {name: make_frame(name) for name in prepare_dataset.SPLIT_NAMES}
        splits["train"].loc[0, "title"] = "Same headline"
        splits["validation"].loc[8, "title"] = "Same headline"
        cleaned, report = prepare_dataset.clean_splits(splits, TOPICS)
        self.assertFalse(any(
            frame["title"].str.casefold().eq("same headline").any()
            for frame in cleaned.values()
        ))
        self.assertEqual(report["ambiguous_rows_isolated"], 2)

    def test_balanced_training_cap_is_deterministic(self):
        frame = make_frame("train")
        first = cap_training_set(frame, 3)
        second = cap_training_set(frame, 3)
        self.assertEqual(first["topic"].value_counts().to_dict(), {topic: 3 for topic in TOPICS})
        self.assertTrue(first.equals(second))

    def test_prepare_writes_balanced_train_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / "raw"
            output_dir = root / "processed"
            metadata_dir = root / "metadata"
            raw_dir.mkdir()
            old_metadata_dir = prepare_dataset.METADATA
            prepare_dataset.METADATA = metadata_dir
            try:
                for split in prepare_dataset.SPLIT_NAMES:
                    make_frame(split).to_parquet(
                        raw_dir / f"{split}_0000.parquet",
                        index=False,
                    )
                report = prepare_dataset.prepare(raw_dir, output_dir)
            finally:
                prepare_dataset.METADATA = old_metadata_dir

            train = pd.read_parquet(output_dir / "train_clean.parquet")
            self.assertEqual(train.columns.tolist(), ["title", "topic"])
            self.assertEqual(
                train["topic"].value_counts().to_dict(),
                {topic: 8 for topic in TOPICS},
            )
            self.assertTrue(
                (metadata_dir / "cleaning_report.json").is_file()
            )
            mapping = json.loads(
                (output_dir / "classes.json").read_text(encoding="utf-8")
            )
            self.assertEqual(mapping["classes"], TOPICS)
            self.assertEqual(report["cleaning"]["duplicate_titles_removed_globally"], 0)


if __name__ == "__main__":
    unittest.main()
