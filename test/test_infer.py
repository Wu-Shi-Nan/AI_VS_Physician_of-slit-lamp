"""Exercise the inference command with a synthetic image and scripted API replies."""

import base64
import csv
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from slitlamp import infer


def model_reply(choices):
    result = {
        "selected_labels": choices,
        "image_quality": "可判读",
        "confidence": {label: 0.9 for label in choices},
        "brief_evidence": {label: "图像依据" for label in choices},
    }
    return {"model": "demo-snapshot", "choices": [
        {"message": {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}}
    ]}


class InferenceTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.out = self.root / "results"
        self.manifest = self.root / "manifest.csv"
        self.source = self.root / "private-case-name.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("note", "private metadata marker")
        Image.new("RGB", (2050, 10)).save(self.source, pnginfo=info)
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows([
                ["image_id", "primary_label", "image_path"],
                ["private-item-id", "Cataract", self.source.name],
            ])
        self.argv = [
            "infer", "--manifest", str(self.manifest), "--image-root", str(self.root),
            "--out", str(self.out), "--model", "GPT-6.2 Astra",
        ]
        self.calls = []
        self.scripted_replies = []
        config = {
            "SLITLAMP_BASE_URL": "https://synthetic.invalid/v1",
            "SLITLAMP_API_KEY": "example-only",
            "MODEL_GPT_6_2_ASTRA": "demo-snapshot",
        }
        self.env = patch.dict(os.environ, config, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def transport(self, model, body):
        self.calls.append(json.loads(body))
        return 200, json.dumps(self.scripted_replies.pop(0))

    def read_rows(self, name):
        with (self.out / name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_invalid_selection_retried_and_each_run_is_independent(self):
        self.scripted_replies.extend([
            model_reply(["角膜炎", "白内障", "眼睑肿物", "色素痣", "倒睫"]),
            model_reply(["正常", "白内障"]),
            model_reply(["白内障", "色素痣", "倒睫", "角膜炎"]),
            model_reply(["正常"]),
            model_reply([]),
        ])
        self.run_command()
        rows = self.read_rows("responses.csv")
        self.assertEqual(len(self.calls), 5)
        self.assertEqual({row["image_id"] for row in rows}, {"private-item-id"})
        self.assertEqual({row["model"] for row in rows}, {"GPT-6.2 Astra"})
        by_run = {row["run"]: json.loads(row["selected_labels"]) for row in rows}
        self.assertEqual(by_run, {
            "1": ["Cataract", "Pigmented nevus", "Trichiasis", "Keratitis"],
            "2": ["Normal"], "3": [],
        })

        for payload in self.calls:
            text = json.dumps(payload, ensure_ascii=False)
            for private in (self.source.name, str(self.root), "private-item-id", "primary_label"):
                self.assertNotIn(private, text)
            self.assertEqual(payload["model"], "demo-snapshot")
            content = payload["messages"][-1]["content"]
            uri = next(part["image_url"]["url"] for part in content if part["type"] == "image_url")
            self.assertTrue(uri.startswith("data:image/png;base64,"))
            with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as img:
                self.assertEqual(max(img.size), 2048)
                self.assertNotIn("private metadata marker", str(img.info))

        self.run_command()
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(rows, self.read_rows("responses.csv"))

    def test_failed_attempts_stay_out_of_scores_and_are_audited(self):
        invalid = model_reply(["正常", "白内障"])
        self.scripted_replies.extend([invalid] * infer.MAX_ATTEMPTS)
        self.run_command(expected=1)
        self.assertEqual(self.read_rows("responses.csv"), [])
        failures = self.read_rows("failures.csv")
        self.assertEqual(len(failures), 1)
        self.assertIn("Normal", failures[0]["error"])
        with sqlite3.connect(self.out / "audit.sqlite3") as db:
            attempts = db.execute("SELECT raw_response, parsed_json FROM attempts").fetchall()
        self.assertEqual(len(attempts), infer.MAX_ATTEMPTS)
        self.assertTrue(all(json.loads(raw) == invalid and parsed is None for raw, parsed in attempts))
        self.scripted_replies.extend([model_reply(["白内障"])] * 3)
        self.run_command()
        self.assertEqual(len(self.read_rows("responses.csv")), 3)
        self.assertEqual(self.read_rows("failures.csv"), [])

    def test_identical_sources_share_one_request_per_run(self):
        duplicate = self.root / "duplicate.png"
        duplicate.write_bytes(self.source.read_bytes())
        with self.manifest.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow(["second-item", "Normal", duplicate.name])
        self.scripted_replies.extend([model_reply(["正常"])] * 3)
        self.run_command()
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(len(self.read_rows("responses.csv")), 6)
        Image.new("RGB", (11, 10)).save(duplicate)
        self.run_command(expected=1)
        self.assertEqual(len(self.calls), 3)

    def run_command(self, expected=0):
        with patch.object(sys, "argv", self.argv), patch.object(infer, "call_api", self.transport), \
                patch("time.sleep"):
            self.assertEqual(infer.main(), expected)
