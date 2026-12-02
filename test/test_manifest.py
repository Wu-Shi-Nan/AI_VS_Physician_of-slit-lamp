import tempfile
import unittest
from pathlib import Path

from slitlamp.manifest import read_manifest, sample_folders, write_manifest
from slitlamp.protocol import FOLDER_TO_LABEL


class ManifestTests(unittest.TestCase):
    def test_deterministic_sampling_and_item_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in FOLDER_TO_LABEL:
                (root / folder).mkdir()
                for name in ("c.JPG", "b.png", "a.jpeg"):
                    (root / folder / name).write_bytes(b"repeated-file-content")
            items = sample_folders(root, cap=2)
            self.assertEqual(items, sample_folders(root, cap=2))
            self.assertEqual(len(items), 34)
            self.assertEqual(len({row["image_id"] for row in items}), 34)
            self.assertTrue(all((root / row["image_path"]).is_file() for row in items))
            self.assertEqual(len(sample_folders(root, cap=100)), 51)
            csv_path = root / "frozen.csv"
            write_manifest(csv_path, items)
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_manifest(csv_path, [])
            self.assertEqual(items, read_manifest(csv_path))

    def test_external_reference_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("image_id,primary_label\ni,正常\n", encoding="utf-8-sig")
            self.assertEqual(read_manifest(path), [{"image_id": "i", "primary_label": "Normal"}])
            for rows in ("i,Normal\ni,正常", "i,unknown", ",Normal"):
                with self.subTest(rows=rows):
                    path.write_text(f"image_id,primary_label\n{rows}\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_manifest(path)


if __name__ == "__main__":
    unittest.main()
