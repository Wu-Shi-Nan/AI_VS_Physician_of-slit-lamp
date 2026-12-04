# Slit-Lamp Image Recognition by General-Purpose Multimodal Artificial Intelligence Models and Ophthalmologists

This repository implements the slit-lamp image assessment and the primary-label inclusion analyses in Tables 1 and 2. Each image item has one primary reference label. A model or ophthalmologist can select up to four of the 17 findings. A response scores one hit when its selections include the primary reference label.

> Select all applicable findings. Multiple selections allowed. Maximum 4. “Normal” must be selected alone.

The public examples are synthetic. To recalculate the manuscript estimates, supply the frozen study image list and the original item-level responses. To run a new inference experiment, also supply de-identified images and the exact deployment identifiers for the models.

## Try the scoring example

Run the commands from the repository root with Python 3.11 or later. Scoring uses the Python standard library and runs offline.

```sh
python -m slitlamp.score \
  --manifest examples/manifest.csv \
  --responses examples/model_responses.csv \
  --readers examples/reader_responses.csv \
  --out results/demo
```

The example contains 18 image items across 17 categories. Each model run has 17 hits. Runs 1 and 3 miss the only eyelid mass item. Run 2 misses one of two normal items. This yields the following checks on the denominators and the order of averaging.

| Synthetic result | Macro inclusion | Sample-weighted inclusion | Run macro range |
| --- | ---: | ---: | ---: |
| Demo model, 3 runs | 95.10% | 94.44% | 2.94 pp |
| Demo group, 3 readers | 94.12% | 94.34% | — |

## Scoring definitions

For a run or reader, let **nᶜ** be the number of scored image items with primary category **c**, and **hᶜ** the number of those items whose submitted response contains **c**. Item order and the order of checked findings have no effect. For example, an item referenced as cataract scores one hit for the selection `["Trichiasis", "Cataract"]`. The reference supplies no adjudication of the additional finding. Confidence and image quality are recorded separately from the score.

| Measure | Calculation within one model run or reader |
| --- | --- |
| Category inclusion (%) | 100 × hᶜ / nᶜ |
| Macro-average inclusion (%) | Arithmetic mean of the 17 category inclusion percentages |
| Sample-weighted inclusion (%) | 100 × (sum of hᶜ across categories) / (sum of nᶜ across categories) |

**Models.** Use the same manifest in all three runs. Calculate each rate in each run, then take the arithmetic mean of the three rates. The run-to-run macro range in percentage points is the highest run macro percentage minus the lowest. Scoring requires exactly one valid response for each manifest item in each of runs 1, 2 and 3 for every supplied model.

**Ophthalmologists.** Each reader's denominator consists of their submitted image responses. Within each experience group, average the individual reader percentages, giving each reader equal weight even when response counts differ. The study has three trainees, three junior ophthalmologists and three senior ophthalmologists. A reader who scored zero items in any category has an undefined 17-category macro. The corresponding reader and group macro cells are blank, and the output reports category and reader coverage. Check the reader counts against the intended roster when preparing Table 2.

**Empty, missing and invalid responses.** An explicitly submitted empty JSON array is a valid abstention under the source prompt and counts as a miss. An unsubmitted physician item has no row. Unknown or duplicate findings, more than four findings, “Normal” combined with another finding, missing model items and duplicate response rows trigger validation errors. API failures are recorded for follow-up. The scorer never converts an API failure into a valid abstention.

## Study configuration and published checks

The reported source pool contained 7,101 images. The evaluation manifest had 1,564 image items per run, with 24 eyelid mass items, 40 lens dislocation items and 100 in each of the other 15 categories. Thus each model contributed 4,692 scored image-run responses. The scorer obtains denominators from the supplied data.

Table 1 provides the reference values below. The configuration variable identifies where to supply the provider's API model or deployment ID.

| Table 1 model name | Configuration variable | Macro (%) | Sample-weighted (%) | Macro range (pp) |
| --- | --- | ---: | ---: | ---: |
| GPT-6.2 Astra | `MODEL_GPT_6_2_ASTRA` | 74.26 | 74.23 | 4.60 |
| Gemini 4 Neon | `MODEL_GEMINI_4_NEON` | 72.72 | 72.98 | 1.96 |
| GPT-6.2 Sol | `MODEL_GPT_6_2_SOL` | 69.67 | 70.82 | 2.71 |
| Claude Opus 5.5 | `MODEL_CLAUDE_OPUS_5_5` | 66.86 | 67.73 | 2.12 |
| Kimi K3.1 Pro | `MODEL_KIMI_K3_1_PRO` | 65.63 | 67.71 | 2.97 |
| Doubao Seed Evolving | `MODEL_DOUBAO_SEED_EVOLVING` | 63.06 | 64.73 | 1.58 |
| Qwen4-Max | `MODEL_QWEN4_MAX` | 58.11 | 60.74 | 4.29 |
| Qwen3.8-Flash | `MODEL_QWEN3_8_FLASH` | 55.13 | 58.29 | 4.36 |

The Table 2 physician-group reference values (macro / sample-weighted) are 55.81% / 55.86% for trainees, 62.78% / 62.86% for junior ophthalmologists and 70.90% / 70.94% for senior ophthalmologists.

## Prepare the inputs

Use UTF-8 CSV with a header. Each `selected_labels` cell contains a JSON array. The example CSVs show the quoting used for arrays inside CSV fields. Model and reader files may use the manuscript's English findings or the Chinese labels and aliases in the vocabulary.

| File | Required columns | Row |
| --- | --- | --- |
| Manifest | `image_id,primary_label` | One item with one primary reference label. Inference also requires `image_path` relative to the image root. |
| Model responses | `image_id,model,run,selected_labels` | One submitted selection for one item, model and run. |
| Reader responses | `image_id,reader,group,selected_labels` | One submitted selection for one item and reader. The pseudonymous reader ID belongs to one group. |

**Existing study cohort.** Export the original item IDs, paths and reference labels to `private/manifest.csv`. Preserve item IDs across all files. The scoring-only manifest can omit the paths. For Table 1, check all eight model names and the 1,564-item denominators. For Table 2, supply each reader's original scored responses.

**New cohort from folders.** The sampler reads the 17 Chinese category folders listed in the vocabulary. It sorts relative paths within each folder and draws without replacement, in fixed folder order, with a seeded Python random generator. A category contributes all items up to the cap. The new manifest freezes the selected paths and assigns each a path-derived identifier. The same source file in different category folders retains a distinct item ID per path. The historical seed and cap alone cannot recover the original item identities. [Vocabulary and folder map](slitlamp/protocol.py)

```sh
python -m slitlamp.manifest --image-root private/images --out private/manifest.csv \
  --seed 20260626 --cap 100
```

## Run the models

1. Install the inference dependency with `python -m pip install -r requirements.txt`. The tested environment used Python 3.12 and Pillow 13.0.0.
2. Copy `.env.example` to `.env`. Enter the HTTPS base URL of a gateway supporting OpenAI-compatible multimodal chat completions, its API key and the exact deployment IDs from your run records. The study materials provide the display names. The deployment IDs and gateway version are author-supplied. Model-specific endpoint, credential and output-token parameter overrides are illustrated in the template.
3. In a POSIX shell, load the settings and start the run. Image pixels are sent to the configured provider. Use de-identified research images approved for that endpoint.

```sh
set -a
. ./.env
set +a

python -m slitlamp.infer --manifest private/manifest.csv \
  --image-root private/images --out results/inference
```

The default runs all eight configured models three times. To select one model, add `--model 'GPT-6.2 Astra'`. Use a separate output directory for a different selection. Repeating the same command resumes completed work. The adapter appends `/chat/completions` to the base URL configured in the template. It sends one user message containing the task and one image, preceded by the system prompt, with no examples or conversation history.

**Prompt and image handling.** The Chinese prompts preserve the source script's findings, evidence instructions and image quality categories. Both prompts specify the four-finding limit and exclusive “Normal” rule. The model must use the exact Chinese task labels and return a JSON object with selections, one confidence value and a short visual justification per selected label, and an image quality rating. Image preparation applies EXIF orientation, converts to RGB, resizes with Lanczos only if the longest side exceeds 2,048 pixels, and exports pixels as PNG with compression level 3. The file name, path, image ID and item-specific reference label stay local. [Prompts and response validation](slitlamp/protocol.py)

**Request and retry policy in this implementation.** The adapter requests up to 500 output tokens with a 120-second timeout. Temperature, sampling seed and other decoding parameters use gateway defaults. A valid reply completes the item. Transient transport errors, supported retryable HTTP errors and malformed or invalid responses receive up to five total attempts per invocation, with exponential backoff and the same prompt. There is a 0.30-second pause after success. A terminal failure stops inference and preserves the audit trail. Rerunning retries unresolved tasks. Between runs, every distinct source image receives a fresh call. Within a model and run, byte-identical sources may share a cached result while keeping their separate item rows. The manifest, API identifiers, prompts, preprocessing and code fingerprints bind the cache to its configuration.

**Inference files.** `responses.csv` holds the validated checklists in English. `failures.csv` lists attempted items with unresolved provider or validation errors. `audit.sqlite3` links each item's source digest to the raw provider responses, timestamps, elapsed times, returned model identifier when available, validated response fields and errors. `run_settings.json` records the requested deployments and protocol settings. Treat the manifest, images, audit records and credentials as private.

## Calculate the study tables

```sh
python -m slitlamp.score --manifest private/manifest.csv \
  --responses results/inference/responses.csv \
  --readers private/reader_responses.csv \
  --out results/study
```

Supply either response file on its own for a model-only or reader-only analysis. Model answers from a historical export can be supplied directly with `--responses`.

| Output | Use |
| --- | --- |
| `model_summary.csv` | Table 1 model means and run macro range. The leading model's row supplies the model values in Table 2. |
| `model_runs.csv` | Macro and sample-weighted percentages, counts and category coverage for each run. |
| `model_by_category.csv` | Hits, scored counts and percentages for each model, run and reference category. |
| `reader_group_summary.csv` | Table 2 group means and reader coverage. |
| `reader_scores.csv` | Individual macro and sample-weighted percentages with counts and category coverage. |
| `reader_by_category.csv` | Hits, scored counts and percentages for each reader and reference category. |

All averaging precedes rounding. Format percentages and percentage-point ranges to two decimal places when preparing the manuscript.

## Verification and scope

Run `python -m unittest discover -s tests -v` from the repository root after installing the inference dependency. The tests use synthetic images and scripted provider responses. They check the four-selection boundary, “Normal” exclusivity, failed requests, resume behavior, label blinding, stratified sampling, both averaging methods and reader-group weighting.

This is a runnable methods implementation assembled from the supplied script excerpt, assessment interface and study summaries. The prompt explicitly states the selection cap. The cohort builder, gateway adapter, retry policy and scoring code make the workflow executable. Historical API identifiers, the frozen cohort and individual model and reader responses are required for an item-level audit of the original study. A new API run may produce different answers.
