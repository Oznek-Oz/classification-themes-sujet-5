import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_dataset
import generate_sample_dataset
import analyze_errors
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
    def test_error_analysis_checks_alignment_and_reports_linguistic_proxies(self):
        test = pd.DataFrame({
            "title": ["La mairie annonce un budget", "Le club gagne la finale"],
            "topic": ["politique", "sport"],
        })
        predictions = pd.DataFrame({
            "theme_reel": ["politique", "sport"],
            "theme_predit": ["sport", "sport"],
        })
        report = analyze_errors.analyze_predictions(
            test, predictions, {"dataset": "fixture", "synthetic": True}
        )
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["confusion_matrix"]["counts"], [[0, 1], [0, 1]])
        self.assertIn(
            "has_name_like_capitalization",
            report["error_rate_by_linguistic_proxy"],
        )
        self.assertIn("Synthetic data", report["warning"])
        with self.assertRaisesRegex(ValueError, "aligned"):
            analyze_errors.analyze_predictions(
                test,
                predictions.assign(theme_reel=["sport", "politique"]),
            )

    def test_synthetic_sample_generator_marks_data_and_writes_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = generate_sample_dataset.generate(root)
            self.assertTrue(manifest["synthetic"])
            self.assertEqual(
                manifest["rows_per_class"],
                {"train": 1250, "validation": 250, "test": 250},
            )
            for name, count in (
                ("train", 5000),
                ("validation", 1000),
                ("test", 1000),
            ):
                frame = pd.read_parquet(root / f"{name}_0000.parquet")
                self.assertEqual(frame.columns.tolist(), ["title", "topic"])
                self.assertEqual(len(frame), count)
                self.assertEqual(frame["title"].nunique(), count)
            self.assertEqual(
                manifest["rows_per_split"],
                {"train": 5000, "validation": 1000, "test": 1000},
            )
            split_titles = {
                name: set(pd.read_parquet(root / f"{name}_0000.parquet")["title"])
                for name in ("train", "validation", "test")
            }
            self.assertFalse(split_titles["train"] & split_titles["validation"])
            self.assertFalse(split_titles["train"] & split_titles["test"])
            self.assertFalse(split_titles["validation"] & split_titles["test"])
            old_metadata_dir = prepare_dataset.METADATA
            prepare_dataset.METADATA = root / "metadata"
            try:
                report = prepare_dataset.prepare(root, root / "processed")
            finally:
                prepare_dataset.METADATA = old_metadata_dir
            self.assertTrue(report["source"]["synthetic"])
            prepared_source = json.loads(
                (root / "processed" / "dataset_source.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(prepared_source["synthetic"])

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
            source_path = output_dir / "dataset_source.json"
            self.assertTrue(source_path.is_file())
            self.assertEqual(
                json.loads(source_path.read_text(encoding="utf-8"))["dataset"],
                "reciTAL/mlsum",
            )
            mapping = json.loads(
                (output_dir / "classes.json").read_text(encoding="utf-8")
            )
            self.assertEqual(mapping["classes"], TOPICS)
            self.assertEqual(report["cleaning"]["duplicate_titles_removed_globally"], 0)


if __name__ == "__main__":
    unittest.main()
