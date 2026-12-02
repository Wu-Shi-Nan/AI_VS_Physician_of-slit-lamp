"""Freeze a category-stratified image-item list, or read an existing item list."""

import argparse
import csv
import hashlib
import os
import random
import tempfile
from pathlib import Path

from .protocol import FOLDER_TO_LABEL, canonical_label


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
FIELDS = ("image_id", "primary_label", "image_path")


def read_manifest(path):
    """Read the frozen cohort. An image_path column is optional for scoring."""
    items = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {"image_id", "primary_label"} <= set(fields):
            raise ValueError("Manifest needs unique columns including image_id and primary_label")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Manifest line {reader.line_num}: wrong number of columns")
            image_id = row["image_id"].strip()
            if not image_id or image_id in seen:
                raise ValueError(f"Manifest line {reader.line_num}: blank or duplicate image_id {image_id!r}")
            try:
                label = canonical_label(row["primary_label"].strip())
            except ValueError as error:
                raise ValueError(f"Manifest line {reader.line_num}: {error}") from error
            seen.add(image_id)
            item = {"image_id": image_id, "primary_label": label}
            if "image_path" in row:
                item["image_path"] = row["image_path"]
            items.append(item)
    if not items:
        raise ValueError("Manifest contains no image items")
    return items


def sample_folders(image_root, cap=100, seed=20260626):
    """Sample without replacement from sorted paths under each source folder."""
    if cap < 1:
        raise ValueError("cap must be positive")
    root = Path(image_root)
    rng = random.Random(seed)
    items = []
    for folder, label in FOLDER_TO_LABEL.items():
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f"Missing reference category folder: {directory}")
        paths = sorted(
            path.relative_to(root).as_posix()
            for path in directory.rglob("*")
            if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
        )
        if not paths:
            raise ValueError(f"No image files in {directory}")
        if len(paths) > cap:
            paths = sorted(rng.sample(paths, cap))
        for relative_path in paths:
            # A repeated photograph under a different source path is a distinct item.
            digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()
            items.append({
                "image_id": f"img-{digest}",
                "primary_label": label,
                "image_path": relative_path,
            })
    return items


def write_manifest(path, items):
    """Publish only a complete new CSV and protect previously frozen manifests."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        temp_path = Path(staging) / "manifest.csv"
        with temp_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(items)
        try:
            os.link(temp_path, destination)
        except FileExistsError as error:
            raise ValueError(
                f"Manifest already exists: {destination}. Reuse it or choose a new path."
            ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True, help="Root containing the 17 Chinese category folders")
    parser.add_argument("--out", type=Path, required=True, help="New private manifest CSV")
    parser.add_argument("--cap", type=int, default=100, help="Maximum items per category (default 100)")
    parser.add_argument("--seed", type=int, default=20260626)
    args = parser.parse_args()
    try:
        items = sample_folders(args.image_root, args.cap, args.seed)
        write_manifest(args.out, items)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(f"Wrote {len(items)} items to {args.out}")


if __name__ == "__main__":
    main()
