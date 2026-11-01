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

1. package scaffold
2. dataset loader
3. strict label parser
4. baseline metrics
5. minimal evaluate CLI
6. first model adapter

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

### Objective

Load the internal JSONL dataset format into a typed in-memory representation.

### Input Format

Each row is expected to look like:

```json
{
  "id": "example_001",
  "premise": "John is slicing vegetables in the kitchen.",
  "hypothesis": "John is slicing vegetables.",
  "label": "entailment",
  "metadata": {
    "source": "custom",
    "phenomenon": "subsentence"
  }
}
```

### Required Behavior

- Read a JSONL file from disk.
- Validate that `id`, `premise`, `hypothesis`, and `label` are present.
- Validate that `label` is one of:
  - `entailment`
  - `contradiction`
  - `neutral`
- Preserve `metadata` as a dictionary.
- Raise clear errors on malformed rows.

### Suggested API

```python
from pathlib import Path

def load_jsonl_dataset(path: Path) -> list[EntailmentExample]:
    ...
```

### Suggested Types

```python
from dataclasses import dataclass, field

@dataclass
class EntailmentExample:
    id: str
    premise: str
    hypothesis: str
    label: str
    metadata: dict = field(default_factory=dict)
```

## 3. Strict Label Parser

### Objective

Turn model output into a valid label or an invalid prediction marker.

### Required Behavior

- Accept only:
  - `entailment`
  - `contradiction`
  - `neutral`
- Normalize obvious formatting noise:
  - surrounding whitespace
  - case differences
- Reject all other outputs.
- Never silently coerce unsupported labels.

### Suggested API

```python
def parse_label(text: str) -> str | None:
    ...
```

Return `None` for invalid outputs.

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

- Invalid predictions must be counted explicitly.
- Do not drop invalid rows before computing metrics.
- Keep the output serializable to JSON.

### Suggested API

```python
def compute_metrics(gold: list[str], predicted: list[str | None]) -> dict:
    ...
```

## 5. Minimal Evaluate CLI

### Objective

Provide one CLI entry point that can evaluate a dataset with a model adapter.

### First Command

```bash
entailment-lab evaluate \
  --model dummy \
  --dataset data/custom/snli_smoke_test.jsonl \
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
- `--output`

Do not add many flags yet.

## 6. First Model Adapter

### Objective

Create a minimal adapter interface and a dummy implementation so the full evaluation flow can be exercised before integrating a real LLM.

### Base Interface

The first interface can stay simple:

```python
class BaseModelAdapter:
    def predict(self, premise: str, hypothesis: str) -> str:
        ...
```

### Dummy Adapter

The dummy adapter may:

- always return `neutral`, or
- use a trivial heuristic

The point is not quality. The point is to verify:

- dataset loading
- prediction loop
- label parsing
- metrics
- output writing

## Prediction Output Format

The first saved prediction file should contain one JSON object per example with fields like:

```json
{
  "id": "snli_smoke_001",
  "gold_label": "entailment",
  "predicted_label": "neutral",
  "raw_output": "neutral",
  "is_valid": true,
  "metadata": {
    "source": "snli"
  }
}
```

## Non-Goals For This Step

Do not implement these yet:

- multiple prompt templates
- few-shot prompting
- Ollama integration
- llama.cpp integration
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
6. do all of the above from a single CLI command
