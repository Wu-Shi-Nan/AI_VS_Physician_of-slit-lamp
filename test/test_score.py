"""Check the two denominators and the level at which repetitions are averaged."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from slitlamp.protocol import LABELS
from slitlamp.score import score


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.out = self.base / "outputs"
        # Five images of the first category, one of each of the other 16.
        self.items = [(f"case_{i}", label) for i, label in enumerate((*LABELS, *([LABELS[0]] * 4)))]
        self.manifest = self.csv("manifest.csv", ["image_id", "primary_label"], self.items)
        self.model_fields = ["model", "run", "image_id", "selected_labels"]
        self.reader_fields = ["group", "reader", "image_id", "selected_labels"]

    def csv(self, name, fields, records):
        file = self.base / name
        with file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(records)
        return file

    def read(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def model_rows(self):
        rows = []
        for run in (1, 2, 3):
            for item, primary in self.items:
                hit = run == 1 or (run == 2 and primary == LABELS[0])
                rows.append(["model", run, item, json.dumps([primary] if hit else [])])
        return rows

    def test_model_run_means_range_and_category_denominators(self):
        rows = self.model_rows()
        # A primary label in second position still counts. Both findings are abnormal.
        first, second = [label for label in LABELS if label != "Normal"][:2]
        target = next(row for row in rows if row[3] == json.dumps([first]))
        target[3] = json.dumps([second, first])
        responses = self.csv("responses.csv", self.model_fields, rows)
        score(self.manifest, responses=responses, out=self.out)
        runs = self.read("model_runs.csv")
        self.assertAlmostEqual(float(runs[1]["macro_inclusion_pct"]), 100 / 17)
        self.assertAlmostEqual(float(runs[1]["sample_weighted_inclusion_pct"]), 500 / 21)
        summary = self.read("model_summary.csv")[0]
        self.assertEqual(summary["n_image_run_responses"], "63")
        self.assertAlmostEqual(float(summary["macro_inclusion_pct"]), (100 + 100 / 17) / 3)
        self.assertAlmostEqual(float(summary["sample_weighted_inclusion_pct"]), (100 + 500 / 21) / 3)
        self.assertEqual(float(summary["run_macro_range_pp"]), 100)
        categories = self.read("model_by_category.csv")
        self.assertEqual(len(categories), 51)
        self.assertEqual(categories[0]["n_scored"], "5")

    def test_model_failure_cannot_reduce_the_scored_denominator(self):
        all_rows = self.model_rows()
        invalid_cases = [
            (all_rows[:-1], "manifest images"),
            (all_rows[:21], "requires runs"),
            (all_rows + [all_rows[0]], "duplicate response"),
            (all_rows + [["model", 3, "unknown-item", "[]"]], "absent"),
        ]
        for rows, message in invalid_cases:
            with self.subTest(message=message):
                responses = self.csv("responses.csv", self.model_fields, rows)
                with self.assertRaisesRegex(ValueError, message):
                    score(self.manifest, responses=responses, out=self.out)
                self.assertFalse(self.out.exists())

    def test_reader_group_gives_each_reader_equal_weight_and_flags_missing_categories(self):
        rows = [["senior", "A", image, json.dumps([primary])] for image, primary in self.items]
        rows += [["senior", "B", image, "[]"] for image, _ in self.items[:17]]
        rows += [["junior", "C", self.items[0][0], "[]"]]
        rows += [["junior", "D", image, json.dumps([primary])] for image, primary in self.items]
        readers = self.csv("readers.csv", self.reader_fields, rows)
        score(self.manifest, readers=readers, out=self.out)
        summary = {row["group"]: row for row in self.read("reader_group_summary.csv")}
        self.assertEqual(summary["senior"]["n_readers"], "2")
        self.assertEqual(summary["senior"]["n_scored_responses"], "38")
        self.assertEqual(float(summary["senior"]["macro_inclusion_pct"]), 50)
        self.assertEqual(float(summary["senior"]["sample_weighted_inclusion_pct"]), 50)
        self.assertEqual(summary["junior"]["n_readers_with_all_categories"], "1")
        self.assertEqual(summary["junior"]["macro_inclusion_pct"], "")
        self.assertEqual(float(summary["junior"]["sample_weighted_inclusion_pct"]), 50)
        reader_c = next(row for row in self.read("reader_scores.csv") if row["reader"] == "C")
        self.assertEqual(reader_c["n_categories_scored"], "1")
        self.assertEqual(reader_c["n_scored"], "1")

    def test_invalid_checklist_and_inconsistent_reader_group_are_rejected(self):
        image = self.items[0][0]
        for selection in ([l for l in LABELS if l != "Normal"][:5], ["Normal", "Cataract"]):
            with self.subTest(selection=selection):
                readers = self.csv("readers.csv", self.reader_fields, [["senior", "A", image, json.dumps(selection)]])
                with self.assertRaises(ValueError):
                    score(self.manifest, readers=readers, out=self.out)
        readers = self.csv("readers.csv", self.reader_fields, [
            ["senior", "A", image, "[]"], ["junior", "A", self.items[1][0], "[]"],
        ])
        with self.assertRaisesRegex(ValueError, "more than one group"):
            score(self.manifest, readers=readers, out=self.out)
