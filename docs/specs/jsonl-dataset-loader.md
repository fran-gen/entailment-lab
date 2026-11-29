# JSONL Dataset Loader Specification

## Goal and Scope

Provide a reusable, typed loader for the repository's internal JSONL format.
Downstream evaluation code must receive validated examples and actionable errors
before any model calls begin.

This specification covers the dataset-loading portion of the broader
[minimal evaluation pipeline](minimal-evaluation-pipeline.md), implemented on
`feat/jsonl-dataset-loader`. Package scaffolding and the editable Pixi installation
are prerequisites already in place.

## Deliverables

```text
src/entailment_lab/datasets/
  __init__.py
  schema.py
  jsonl_loader.py
tests/
  fixtures/
    nli_examples.jsonl
  test_jsonl_loader.py
```

- Define the example dataclass and supported label type in `schema.py`.
- Implement loading and validation in `jsonl_loader.py`.
- Export the public types, error, and loader from `datasets/__init__.py`.
- Add automated tests and a separate local smoke-dataset acceptance check.

## Public API

```python
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

type Label = Literal["entailment", "contradiction", "neutral"]


@dataclass
class EntailmentExample:
    id: str
    premise: str
    hypothesis: str
    label: Label
    metadata: dict[str, object] = field(default_factory=dict)


class DatasetValidationError(ValueError):
    """A dataset record or dataset-level constraint is invalid."""


def load_jsonl_dataset(path: Path) -> list[EntailmentExample]:
    ...
```

The error class belongs in `jsonl_loader.py`. Runtime validation occurs at the
loader boundary; direct dataclass construction is not a validated public input
boundary in this feature. Type annotations alone do not validate decoded JSON.

Supported imports must include:

```python
from entailment_lab.datasets import (
    DatasetValidationError,
    EntailmentExample,
    Label,
    load_jsonl_dataset,
)
```

## Input Contract

Each nonblank physical line contains one complete JSON object:

```json
{"id": "example_001", "premise": "A dog runs.", "hypothesis": "An animal runs.", "label": "entailment", "metadata": {"source": "custom"}}
```

| Field | Requirement |
| --- | --- |
| `id` | Required string containing at least one non-whitespace character; unique within the file. |
| `premise` | Required string containing at least one non-whitespace character. |
| `hypothesis` | Required string containing at least one non-whitespace character. |
| `label` | Required string exactly equal to `entailment`, `contradiction`, or `neutral`. |
| `metadata` | Optional JSON object; absent means a new empty dictionary for that example. |

Preserve valid field values exactly, including punctuation, Unicode, whitespace
inside or around text, and nested metadata. Use whitespace checks only to detect
empty text. Do not trim or normalize stored values. IDs are compared exactly as
provided. Supplied `metadata: null` is invalid.

## Loading and Validation Rules

1. Read the supplied path as UTF-8 with a context manager, one line at a time.
2. Skip blank and whitespace-only lines, retaining physical line numbering.
3. Decode each remaining line and verify it is an object before accessing fields.
   Reject bare `NaN`, `Infinity`, and `-Infinity` anywhere in a record.
4. Validate the input contract without coercing values or normalizing labels.
5. Reject unknown top-level fields to catch schema mistakes. Arbitrary keys are
   permitted inside `metadata`.
6. Reject duplicate IDs, even when the records otherwise match. Distinct IDs may
   share a premise or even a sentence pair; the loader does not deduplicate text.
7. Return examples in source order only after the entire file passes validation.
   On failure, return no partial result.
8. Reject a file containing no records, including empty and whitespace-only files.

Do not silently remove rows with unsupported labels such as SNLI's `-`. Cleaning
source datasets belongs in preparation utilities. Neither the smoke-set size nor
its class distribution is a general loader constraint.

## Error Contract

- Raise `DatasetValidationError` for malformed JSON, non-object records, invalid
  fields, duplicate IDs, unknown fields, and files with no records.
- Record errors must include the input path, one-based physical line number,
  and a useful reason naming the field or failed rule.
- Empty-file errors must identify the path and state that there are no records;
  they do not require a line number.
- Preserve the original JSON decoding exception as the cause when wrapping it.
- Let filesystem errors such as `FileNotFoundError`, `IsADirectoryError`, and
  `PermissionError` propagate. Let invalid UTF-8 raise `UnicodeDecodeError`.
- Do not catch every exception, print errors instead of raising them, or include
  full sentence contents in error messages unnecessarily.

Example message, with wording allowed to vary:

```text
tests/fixtures/invalid.jsonl:3: label must be one of entailment, contradiction, neutral
```

## Implementation Constraints

- Target Python 3.14 and the existing `src/` package layout.
- Use the standard library for loading and validation. Polars, PyArrow,
  Hugging Face, and schema frameworks are not required for this feature.
- Keep imports free of downloads, file writes, and other side effects.
- Keep the public loader simple: one `Path` argument and a materialized list.
  A streaming public API and configurable validation modes are out of scope.
- Add Pytest to the Pixi development environment and regenerate `pixi.lock`
  through Pixi when implementing tests. Do not add Pytest as a runtime dependency.

## Automated Tests

Commit a tiny synthetic fixture with three records, one per label. Include nested
metadata and Unicode text; omit metadata from at least one record. Tests must not
require ignored `data/`, internet access, credentials, or a running model.

Use `tmp_path` for malformed files and edge cases. Cover:

- Correct dataclass instances, label values, source order, and unchanged text.
- Preservation of nested metadata and independent defaults for missing metadata.
- Every missing required field and incorrect field type.
- Empty and whitespace-only required text fields.
- Unsupported labels, including `-`, uppercase labels, and padded labels.
- Metadata supplied as `null`, a list, or a scalar.
- Non-object JSON values and malformed JSON after an otherwise valid record.
- Non-JSON numeric constants inside metadata.
- Duplicate IDs and unknown top-level fields.
- Blank lines between records, errors after blank lines with correct line numbers,
  empty and whitespace-only files, and a final record without a newline.
- Missing paths, invalid UTF-8, and JSON errors with preserved causes.

Assert the public error type and relevant context rather than coupling tests to
every character of an error message.

Run from the repository root:

```bash
pixi run python -m pytest tests/
```

## Smoke Dataset Acceptance Check

When `data/custom/snli_smoke_test.jsonl` is available locally, run this separately
from the fixture-based tests. It must exercise the public loader:

```bash
pixi run python - <<'PY'
from collections import Counter
from pathlib import Path

from entailment_lab.datasets import load_jsonl_dataset

examples = load_jsonl_dataset(Path("data/custom/snli_smoke_test.jsonl"))
counts = Counter(example.label for example in examples)
assert len(examples) == 100, len(examples)
assert counts == {"entailment": 34, "contradiction": 33, "neutral": 33}, counts
print(f"Loaded {len(examples)} examples: {dict(counts)}")
PY
```

If the dataset is absent, report this acceptance check as not run. Do not download
or regenerate it automatically during tests. Fixture tests must still pass.

## Non-Goals

- Model adapters, prompts, output parsing, metrics, or CLI implementation.
- Hugging Face downloading or publishing.
- Sampling, split creation, SNLI cleanup, or dataset export.
- Adding or inferring semantic phenomenon or difficulty annotations.
- Supporting additional input formats or building a dataset registry.

## Definition of Done

- The public API loads valid files into typed examples with preserved values.
- Validation and errors follow the documented rules, including edge cases.
- All automated tests pass in Pixi without local datasets or external services.
- The local 100-example check passes with counts `34/33/33`, or its absence is
  explicitly recorded as an outstanding acceptance check.
- The package remains importable through its editable installation.
- This specification stays synchronized with any agreed contract changes.
