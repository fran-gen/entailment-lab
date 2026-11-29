"""Load and validate the internal JSONL dataset format."""

import json
from pathlib import Path
from typing import Never, cast

from .schema import VALID_LABELS, EntailmentExample, Label

_REQUIRED_FIELDS = ("id", "premise", "hypothesis", "label")
_ALLOWED_FIELDS = frozenset((*_REQUIRED_FIELDS, "metadata"))


class DatasetValidationError(ValueError):
    """A dataset record or dataset-level constraint is invalid."""


def _reject_non_json_constant(token: str) -> Never:
    raise ValueError(f"{token} is not a valid JSON constant")


def _validate_record(record: object, location: str) -> EntailmentExample:
    if not isinstance(record, dict):
        raise DatasetValidationError(f"{location}: record must be a JSON object")

    unknown_fields = record.keys() - _ALLOWED_FIELDS
    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise DatasetValidationError(f"{location}: unknown fields: {names}")

    for name in _REQUIRED_FIELDS:
        if name not in record:
            raise DatasetValidationError(f"{location}: missing required field '{name}'")
        value = record[name]
        if not isinstance(value, str):
            raise DatasetValidationError(f"{location}: {name} must be a string")
        if not value.strip():
            raise DatasetValidationError(
                f"{location}: {name} must contain a non-whitespace character"
            )

    label = record["label"]
    if label not in VALID_LABELS:
        allowed = ", ".join(VALID_LABELS)
        raise DatasetValidationError(f"{location}: label must be one of {allowed}")

    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DatasetValidationError(f"{location}: metadata must be a JSON object")

    return EntailmentExample(
        id=record["id"],
        premise=record["premise"],
        hypothesis=record["hypothesis"],
        label=cast(Label, label),
        metadata=metadata,
    )


def load_jsonl_dataset(path: Path) -> list[EntailmentExample]:
    """Load all examples in source order, rejecting invalid or empty datasets.

    Blank lines are skipped. Record validation errors include the path and
    physical line number. Filesystem and UTF-8 decoding errors propagate.
    """
    examples: list[EntailmentExample] = []
    seen_ids: set[str] = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            location = f"{path}:{line_number}"
            try:
                record = json.loads(line, parse_constant=_reject_non_json_constant)
            except ValueError as error:
                raise DatasetValidationError(
                    f"{location}: invalid JSON: {error}"
                ) from error

            example = _validate_record(record, location)
            if example.id in seen_ids:
                raise DatasetValidationError(
                    f"{location}: duplicate id '{example.id}'"
                )
            seen_ids.add(example.id)
            examples.append(example)

    if not examples:
        raise DatasetValidationError(f"{path}: dataset contains no records")

    return examples
