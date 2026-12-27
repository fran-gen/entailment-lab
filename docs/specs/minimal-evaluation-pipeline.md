# Minimal Evaluation Pipeline Specification

This note captures the next implementation steps for turning the current SNLI exploration work into a usable evaluation pipeline.

## Goal

Build the smallest end-to-end version of `entailment-lab` that can:

- load a dataset in the repo's JSONL format
- run a model adapter on each `(premise, hypothesis)` pair
- parse the model output into one of the three labels
- compute baseline metrics
- save predictions for later analysis

The first target dataset should be the local smoke dataset:

- `data/custom/snli_smoke_test.jsonl`

## Scope Order

Implement the next features in this order:

1. package scaffold (implemented)
2. dataset loader (implemented)
3. prediction validation and zero-shot prompts
4. baseline metrics
5. dummy adapter and runner
6. minimal evaluate CLI

## 1. Package Scaffold

Create this initial structure:

```text
src/
  entailment_lab/
    __init__.py
    cli.py
    datasets/
      __init__.py
      jsonl_loader.py
      schema.py
    metrics/
      __init__.py
      classification.py
    prompts/
      __init__.py
    models/
      __init__.py
      base.py
      dummy.py
    runners/
      __init__.py
      evaluate.py
```

### Requirements

- Keep the structure small.
- Avoid premature abstractions.
- Prefer plain dataclasses or TypedDicts over a large framework.

## 2. Dataset Loader

Use the existing [JSONL loader](jsonl-dataset-loader.md) to validate the
entire input before inference. It returns a list of `EntailmentExample`
objects in source order. Reuse its public `Label` type for predictions.

## 3. Prediction Validation and Prompts

Follow the [model inference and prediction validation spec](model-inference-and-prediction-validation.md)
for the exact response formats, examples, statuses, and acceptance checks.
Build a versioned zero-shot prompt using only the two sentences as example data.
Select one output mode per run:

- `structured`: validate a single-field JSON object with Pydantic and the shared `Label` type.
- `text`: match the complete response against the documented labels and phrases.

Keep the raw output even when validation fails. Do not repair answers or retry classification.

## 4. Baseline Metrics

### Objective

Compute the core metrics promised in the README.

### First Metrics to Implement

- accuracy
- macro-F1
- per-label precision
- per-label recall
- per-label F1
- confusion matrix
- invalid output rate

### Requirements

- Count invalid answers as misses. Report request errors separately and flag incomplete runs.
- Keep the output serializable to JSON.

## 5. Dummy Adapter and Runner

The runner builds the prompt, calls one adapter per example, validates the
response, and joins the result with the reference data for scoring. The dummy
returns `neutral` in text mode or `{"label":"neutral"}` in structured mode.
It requires no credentials, network access, or local model.

## 6. Minimal Evaluate CLI

### Objective

Provide one CLI entry point that can evaluate a dataset with a model adapter.

### First Command

```bash
pixi run entailment-lab evaluate \
  --model dummy \
  --dataset data/custom/snli_smoke_test.jsonl \
  --output-mode structured \
  --output results/predictions/dummy-smoke.jsonl
```

### Required Behavior

- Load dataset
- Run model adapter on each example
- Parse predicted label
- Save per-example predictions
- Print summary metrics

### Suggested CLI Options

- `--model`
- `--dataset`
- `--output-mode` (required: `structured` or `text`)
- `--output`

Do not add many flags yet.

## Prediction Output Format

Write one JSON object per loaded example in dataset order using the
[prediction record contract](model-inference-and-prediction-validation.md#prediction-records-and-scoring).

## Non-Goals For This Step

Do not implement these yet:

- prompt comparisons beyond the two output modes
- few-shot prompting
- real model integrations (LiteLLM and direct adapters)
- report generation
- dataset registry/config files
- advanced phenomenon slicing

## Definition of Done

This spec is complete when the repo can:

1. load `data/custom/snli_smoke_test.jsonl`
2. run a dummy adapter across all rows
3. parse predictions safely
4. compute baseline metrics
5. write a prediction artifact to `results/predictions/`
6. do all of the above from a single CLI command in either output mode, with
   100 predictions, 33 correct, and no invalid answers or request errors
