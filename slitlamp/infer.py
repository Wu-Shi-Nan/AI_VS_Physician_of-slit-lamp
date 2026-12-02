"""Run blinded, zero-shot inference against configured chat/completions endpoints."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import PIL
from PIL import Image, ImageOps

from . import protocol
from .manifest import read_manifest

MODELS = {
    "GPT-6.2 Astra": "MODEL_GPT_6_2_ASTRA",
    "Gemini 4 Neon": "MODEL_GEMINI_4_NEON",
    "GPT-6.2 Sol": "MODEL_GPT_6_2_SOL",
    "Claude Opus 5.5": "MODEL_CLAUDE_OPUS_5_5",
    "Kimi K3.1 Pro": "MODEL_KIMI_K3_1_PRO",
    "Doubao Seed Evolving": "MODEL_DOUBAO_SEED_EVOLVING",
    "Qwen4-Max": "MODEL_QWEN4_MAX",
    "Qwen3.8-Flash": "MODEL_QWEN3_8_FLASH",
}
MAX_SIDE, PNG_COMPRESSION = 2048, 3
MAX_TOKENS, TIMEOUT, MAX_ATTEMPTS = 500, 120, 5
REQUEST_PAUSE = 0.30


@dataclass(frozen=True)
class Deployment:
    name: str
    api_id: str
    base_url: str
    token_field: str
    key: str = field(repr=False)

    def settings(self):
        return dict(name=self.name, api_id=self.api_id, base_url=self.base_url,
                    token_field=self.token_field)


def deployment(name):
    prefix = MODELS[name]
    api_id = os.environ.get(prefix, "").strip()
    base = (os.environ.get(prefix + "_BASE_URL") or os.environ.get("SLITLAMP_BASE_URL", "")).strip().rstrip("/")
    key = (os.environ.get(prefix + "_API_KEY") or os.environ.get("SLITLAMP_API_KEY")
           or os.environ.get("DMX_PLATFORM_API_KEY", "")).strip()
    token_field = os.environ.get(prefix + "_TOKEN_FIELD", "max_tokens")
    if not api_id:
        raise ValueError(f"Set {prefix} to the actual deployment ID for {name}.")
    url = urlsplit(base)
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or not (url.scheme == "https" or (local and url.scheme == "http"))):
        raise ValueError(f"Set an HTTPS API base URL for {name}, without credentials or query parameters.")
    if not key:
        raise ValueError(f"Set SLITLAMP_API_KEY or {prefix}_API_KEY for {name}.")
    if token_field not in {"max_tokens", "max_completion_tokens"}:
        raise ValueError(f"Unsupported {prefix}_TOKEN_FIELD: {token_field}")
    return Deployment(name, api_id, base, token_field, key)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode_image(source_bytes):
    """Apply EXIF orientation, remove metadata and encode pixels as a PNG."""
    with Image.open(io.BytesIO(source_bytes)) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        img.info.clear()
        dest = io.BytesIO()
        img.save(dest, format="PNG", compress_level=PNG_COMPRESSION)
    return dest.getvalue()


def payload(model, encoded_png):
    url = "data:image/png;base64," + base64.b64encode(encoded_png).decode("ascii")
    return {
        "model": model.api_id, model.token_field: MAX_TOKENS,
        "messages": [
            {"role": "system", "content": protocol.SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": protocol.USER_PROMPT},
                {"type": "image_url", "image_url": {"url": url}},
            ]},
        ],
    }


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def call_api(model, body):
    """Return HTTP status and full response text, including provider errors."""
    request = Request(model.base_url + "/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + model.key,
    })
    try:
        response = build_opener(NoRedirect()).open(request, timeout=TIMEOUT)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.read().decode("utf-8", errors="replace")


def unpack(raw):
    envelope = json.loads(raw)
    try:
        choice = envelope["choices"][0]
        if choice.get("finish_reason") in {"length", "content_filter"}:
            raise ValueError(f"Provider finish_reason={choice['finish_reason']}")
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Missing assistant text.")
    except (AttributeError, IndexError, KeyError, TypeError) as err:
        raise ValueError("Invalid chat/completions envelope.") from err
    return protocol.parse_response(content), envelope.get("model")


def snapshot(manifest, models, runs):
    return {
        "manifest_sha256": digest(manifest.read_bytes()), "runs": runs,
        "models": [m.settings() for m in models],
        "system_prompt": protocol.SYSTEM_PROMPT, "user_prompt": protocol.USER_PROMPT,
        "long_side": MAX_SIDE, "png_compression": PNG_COMPRESSION, "pillow": PIL.__version__,
        "max_output_tokens": MAX_TOKENS, "timeout_seconds": TIMEOUT,
        "max_attempts_per_invocation": MAX_ATTEMPTS, "minimum_pause_seconds": REQUEST_PAUSE,
        "inference_code_sha256": digest(Path(__file__).read_bytes()),
        "protocol_code_sha256": digest(Path(protocol.__file__).read_bytes()),
    }


def prepare_db(db, settings, out):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, json TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS items (image_id TEXT PRIMARY KEY, image_sha256 TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, model TEXT NOT NULL, run INTEGER NOT NULL,
            image_sha256 TEXT NOT NULL, started_utc TEXT NOT NULL, elapsed_s REAL NOT NULL,
            http_status INTEGER, raw_response TEXT, error TEXT, parsed_json TEXT, returned_model TEXT
        );
        CREATE INDEX IF NOT EXISTS by_task ON attempts(model, run, image_sha256);
        CREATE UNIQUE INDEX IF NOT EXISTS one_success ON attempts(model, run, image_sha256)
            WHERE parsed_json IS NOT NULL;
    """)
    record = json.dumps(settings, sort_keys=True, ensure_ascii=False, indent=2)
    previous = db.execute("SELECT json FROM settings WHERE id=1").fetchone()
    if previous and record != previous[0]:
        raise ValueError("Settings, code or manifest changed. Use a new --out directory.")
    with db:
        db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (record,))
    path = out / "run_settings.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(record + "\n", encoding="utf-8")
    temp.replace(path)


def register_item(db, image_id, sha):
    row = db.execute("SELECT image_sha256 FROM items WHERE image_id=?", (image_id,)).fetchone()
    if row and sha != row[0]:
        raise ValueError(f"Source bytes changed for {image_id}. Use a new --out directory.")
    with db:
        db.execute("INSERT OR IGNORE INTO items VALUES (?, ?)", (image_id, sha))


def collect(db, model, run, sha, image):
    task = (model.name, run, sha)
    cached = db.execute("""SELECT 1 FROM attempts WHERE model=? AND run=? AND image_sha256=?
                           AND parsed_json IS NOT NULL""", task).fetchone()
    if cached:
        return
    body = json.dumps(payload(model, image), ensure_ascii=False).encode("utf-8")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.monotonic()
        utc = datetime.now(timezone.utc).isoformat()
        status = raw = error = parsed = returned = None
        retryable = True
        try:
            status, raw = call_api(model, body)
            if status == 200:
                parsed, returned = unpack(raw)
            else:
                error = f"HTTP {status}"
                retryable = status in {408, 409, 425, 429} or status >= 500
        except (OSError, HTTPException, URLError) as exc:
            error = f"Transport failure: {type(exc).__name__}"
        except ValueError as exc:
            error = f"Invalid response: {exc}"
        elapsed = time.monotonic() - start
        serialized = json.dumps(parsed, ensure_ascii=False) if parsed is not None else None
        with db:
            db.execute("""INSERT INTO attempts(model,run,image_sha256,started_utc,elapsed_s,
                          http_status,raw_response,error,parsed_json,returned_model)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (*task, utc, elapsed, status, raw, error, serialized, returned))
        if serialized is not None:
            time.sleep(REQUEST_PAUSE)
            return
        if not retryable or attempt == MAX_ATTEMPTS:
            raise RuntimeError(f"{model.name}, run {run}: {error}. See attempts in audit.sqlite3.")
        time.sleep(2 ** (attempt - 1))


def write_csv(out, name, header, rows):
    path = out / name
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(path)


def export(db, out):
    latest = db.execute("""
        WITH latest AS (SELECT max(id) AS id FROM attempts GROUP BY model, run, image_sha256)
        SELECT i.image_id, a.model, a.run, a.parsed_json, a.error
        FROM latest JOIN attempts a ON a.id=latest.id JOIN items i USING(image_sha256)
        ORDER BY a.model, a.run, i.image_id
    """)
    valid, failed = [], []
    for image_id, model, run, result, error in latest:
        if result is None:
            failed.append((image_id, model, run, error))
        else:
            selected = json.loads(result)["selected_labels"]
            valid.append((image_id, model, run, json.dumps(selected, ensure_ascii=False)))
    columns = ["image_id", "model", "run"]
    write_csv(out, "responses.csv", columns + ["selected_labels"], valid)
    write_csv(out, "failures.csv", columns + ["error"], failed)


def resolve_inputs(items, root):
    root = root.resolve(strict=True)
    inputs = []
    for item in items:
        image_id = item["image_id"]
        rel = Path(item.get("image_path") or "")
        if rel.is_absolute():
            raise ValueError(f"{image_id} requires an image_path relative to --image-root.")
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"{image_id} has a missing or out-of-root image_path.")
        inputs.append((image_id, path))
    return inputs


def run(args):
    names = args.model or list(MODELS)
    if args.runs < 1 or len(set(names)) != len(names):
        raise ValueError("Supply a positive run count and unique model names.")
    models = [deployment(name) for name in names]
    endpoints = {(m.api_id, m.base_url) for m in models}
    if len(endpoints) != len(models):
        raise ValueError("Two model names resolve to the same API endpoint and deployment ID.")
    inputs = resolve_inputs(read_manifest(args.manifest), args.image_root)
    settings = snapshot(args.manifest, models, args.runs)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # A held SQLite write transaction on a separate file serializes all writers, including
    # CSV exports. The OS releases this lock after a crash, while audit commits survive.
    with closing(sqlite3.connect(out / "writer.lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ValueError("Another inference process is using this output directory.") from exc
        with closing(sqlite3.connect(out / "audit.sqlite3")) as db:
            prepare_db(db, settings, out)
            try:
                for index, (image_id, path) in enumerate(inputs, start=1):
                    try:
                        source_bytes = path.read_bytes()
                        sha = digest(source_bytes)
                        image = encode_image(source_bytes)
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        raise ValueError(f"Cannot load image for {image_id}: {exc}") from exc
                    register_item(db, image_id, sha)
                    for run_no in range(1, args.runs + 1):
                        for model in models:
                            collect(db, model, run_no, sha, image)
                    print(f"Completed {index}/{len(inputs)} image items", flush=True)
            finally:
                export(db, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="Private output directory. Reuse to resume the same run settings.")
    parser.add_argument("--model", choices=MODELS, action="append",
                        help="Table 1 name, repeatable. Default: all eight models.")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of independent requests per distinct image and model. Default: 3.")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        print(f"Inference stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
