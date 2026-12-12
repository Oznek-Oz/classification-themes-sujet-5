import sys
import tempfile
import unittest
import json
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prepare_corpus


class PrepareCorpusTests(unittest.TestCase):
    def test_normalise_title_and_key(self):
        title = "  Le   titre\u00a0avec  espaces\n"
        self.assertEqual(
            prepare_corpus.normalise_title(title),
            "Le titre avec espaces",
        )
        self.assertEqual(
            prepare_corpus.title_key("Économie mondiale"),
            "économie mondiale",
        )

    def test_synthetic_prepare_is_balanced_and_has_no_duplicates(self):
        articles = []
        for topic in ("culture", "economie", "politique", "sport"):
            for index in range(20):
                articles.append({
                    "title": f"  Titre {topic} {index}  ",
                    "topic": topic,
                    "date": "2010-01-01",
                    "url": f"https://example.test/{topic}/{index}",
                })

        old_stream = prepare_corpus.stream_records
        prepare_corpus.stream_records = lambda url: iter(articles)
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "data").mkdir()
                report = prepare_corpus.prepare(
                    "https://example.test/mlsum",
                    20,
                    root,
                    ["culture", "economie", "politique", "sport"],
                )

                for name in ("train", "validation", "test"):
                    frame = pd.read_csv(root / "data" / "processed" / f"{name}.csv")
                    self.assertFalse(frame["title"].isna().any())
                    self.assertEqual(frame["topic"].nunique(), 4)

                self.assertEqual(report["split_sizes"]["train"], 56)
                self.assertEqual(report["split_sizes"]["validation"], 12)
                self.assertEqual(report["split_sizes"]["test"], 12)
                self.assertTrue(all(
                    count == 0
                    for count in report["duplicate_intersections"].values()
                ))
        finally:
            prepare_corpus.stream_records = old_stream

    def test_reads_local_jsonl_extract(self):
        articles = [
            {"title": f"Headline {topic} {index}", "topic": topic}
            for topic in ("culture", "economie", "politique", "sport")
            for index in range(20)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_file = root / "mlsum_extract.jsonl"
            data_file.write_text(
                "".join(json.dumps(item) + "\n" for item in articles),
                encoding="utf-8",
            )
            result = list(prepare_corpus.stream_records(data_file))

        self.assertEqual(len(result), 80)
        self.assertEqual(result[0]["topic"], "culture")


if __name__ == "__main__":
    unittest.main()
