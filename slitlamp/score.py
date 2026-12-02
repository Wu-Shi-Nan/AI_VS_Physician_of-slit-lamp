"""Compute primary-label inclusion using the manuscript's run and reader weights."""

import argparse
import csv
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .manifest import read_manifest
from .protocol import LABELS, canonical_labels


RUNS = ("1", "2", "3")
CATEGORY_FIELDS = ("primary_label", "n_scored", "n_hits", "inclusion_pct")
UNIT_FIELDS = (
    "n_scored", "n_hits", "n_categories_scored",
    "macro_inclusion_pct", "sample_weighted_inclusion_pct",
)
MODEL_FIELDS = (
    "model", "n_runs", "n_images_per_run", "n_image_run_responses",
    "macro_inclusion_pct", "sample_weighted_inclusion_pct", "run_macro_range_pp",
)
GROUP_FIELDS = (
    "group", "n_readers", "n_readers_with_all_categories", "n_scored_responses",
    "macro_inclusion_pct", "sample_weighted_inclusion_pct",
)


def read_responses(path, references, identity):
    """Group submitted checklists by run or reader. Each image may appear once per unit."""
    required = (*identity, "image_id", "selected_labels")
    units = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle, strict=True)
        header = rows.fieldnames or []
        if len(set(header)) != len(header) or not set(required).issubset(header):
            raise ValueError(f"{path} needs distinct columns including {', '.join(required)}")
        for row in rows:
            try:
                if None in row or any(row[col] is None for col in header):
                    raise ValueError("column count differs from the header")
                key = tuple(row[col].strip() for col in identity)
                if not all(key):
                    raise ValueError("blank model, run, reader or group")
                image_id = row["image_id"].strip()
                if image_id not in references:
                    raise ValueError(f"image_id {image_id!r} is absent from the manifest")
                if image_id in units[key]:
                    raise ValueError(f"duplicate response for {key}, image {image_id!r}")
                selected = canonical_labels(json.loads(row["selected_labels"]))
                units[key][image_id] = references[image_id] in selected
            except ValueError as exc:
                raise ValueError(f"{path}, line {rows.line_num}: {exc}") from exc
    if not units:
        raise ValueError(f"{path} contains no submitted responses")
    return units


def summarize_unit(responses, references):
    n_scored, n_hits = Counter(), Counter()
    for image_id, hit in responses.items():
        label = references[image_id]
        n_scored[label] += 1
        n_hits[label] += int(hit)
    categories = []
    for label in LABELS:
        n = n_scored[label]
        categories.append({
            "primary_label": label, "n_scored": n, "n_hits": n_hits[label],
            "inclusion_pct": 100 * n_hits[label] / n if n else None,
        })
    rates = [row["inclusion_pct"] for row in categories if row["n_scored"]]
    hits = sum(n_hits.values())
    unit = {
        "n_scored": len(responses), "n_hits": hits, "n_categories_scored": len(rates),
        "macro_inclusion_pct": mean(rates) if len(rates) == len(LABELS) else None,
        "sample_weighted_inclusion_pct": 100 * hits / len(responses),
    }
    return unit, categories


def model_tables(path, references):
    units = read_responses(path, references, ("model", "run"))
    runs_per_model = defaultdict(set)
    for model, run in units:
        runs_per_model[model].add(run)

    categories, run_scores, summaries = [], [], []
    for model, runs in sorted(runs_per_model.items()):
        if runs != set(RUNS):
            raise ValueError(f"{model!r} requires runs 1, 2, 3; found {sorted(runs)}")
        scores = []
        for run in RUNS:
            responses = units[model, run]
            if len(responses) != len(references):
                raise ValueError(
                    f"{model!r}, run {run} has {len(responses)} of {len(references)} "
                    "manifest images. Complete this run before scoring."
                )
            unit, detail = summarize_unit(responses, references)
            prefix = {"model": model, "run": run}
            categories.extend(prefix | row for row in detail)
            run_scores.append(prefix | unit)
            scores.append(unit)
        macros = [row["macro_inclusion_pct"] for row in scores]
        summaries.append({
            "model": model, "n_runs": len(scores), "n_images_per_run": len(references),
            "n_image_run_responses": sum(row["n_scored"] for row in scores),
            "macro_inclusion_pct": mean(macros),
            "sample_weighted_inclusion_pct": mean(row["sample_weighted_inclusion_pct"] for row in scores),
            "run_macro_range_pp": max(macros) - min(macros),
        })
    summaries.sort(key=lambda row: -row["macro_inclusion_pct"])
    return {
        "model_by_category.csv": (("model", "run", *CATEGORY_FIELDS), categories),
        "model_runs.csv": (("model", "run", *UNIT_FIELDS), run_scores),
        "model_summary.csv": (MODEL_FIELDS, summaries),
    }


def reader_tables(path, references):
    units = read_responses(path, references, ("group", "reader"))
    reader_groups = {}
    categories, readers, groups = [], [], []
    group_scores = defaultdict(list)
    for (group, reader), responses in sorted(units.items()):
        if reader_groups.setdefault(reader, group) != group:
            raise ValueError(f"reader {reader!r} occurs in more than one group")
        unit, detail = summarize_unit(responses, references)
        prefix = {"group": group, "reader": reader}
        categories.extend(prefix | row for row in detail)
        readers.append(prefix | unit)
        group_scores[group].append(unit)

    for group, scores in group_scores.items():
        macros = [row["macro_inclusion_pct"] for row in scores if row["macro_inclusion_pct"] is not None]
        groups.append({
            "group": group, "n_readers": len(scores), "n_readers_with_all_categories": len(macros),
            "n_scored_responses": sum(row["n_scored"] for row in scores),
            "macro_inclusion_pct": mean(macros) if len(macros) == len(scores) else None,
            "sample_weighted_inclusion_pct": mean(row["sample_weighted_inclusion_pct"] for row in scores),
        })
    return {
        "reader_by_category.csv": (("group", "reader", *CATEGORY_FIELDS), categories),
        "reader_scores.csv": (("group", "reader", *UNIT_FIELDS), readers),
        "reader_group_summary.csv": (GROUP_FIELDS, groups),
    }


def write_table(path, fields, rows):
    """Publish only a finished CSV when replacing an earlier score table."""
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()
                })
        os.replace(temp, path)


def score(manifest, responses=None, readers=None, out=None):
    if responses is None and readers is None:
        raise ValueError("supply --responses and/or --readers")
    if out is None:
        raise ValueError("supply an output directory")
    references = {row["image_id"]: row["primary_label"] for row in read_manifest(manifest)}
    missing = set(LABELS) - set(references.values())
    if missing:
        raise ValueError(f"17-category evaluation requires manifest categories: {', '.join(sorted(missing))}")
    tables = {}
    if responses is not None:
        tables.update(model_tables(responses, references))
    if readers is not None:
        tables.update(reader_tables(readers, references))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = {Path(p).resolve() for p in (manifest, responses, readers) if p is not None}
    if any((out / name).resolve() in inputs for name in tables):
        raise ValueError("an output table would overwrite an input file")
    for name, (fields, rows) in tables.items():
        write_table(out / name, fields, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="fixed primary labels by image_id")
    parser.add_argument("--responses", type=Path, help="model responses for three complete runs per model")
    parser.add_argument("--readers", type=Path, help="submitted reader responses, one row per scored image")
    parser.add_argument("--out", type=Path, required=True, help="output directory for aggregate CSV files")
    args = parser.parse_args()
    try:
        score(args.manifest, args.responses, args.readers, args.out)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"Scoring failed: {exc}\n")


if __name__ == "__main__":
    main()
