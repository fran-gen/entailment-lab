"""Behavioral tests for the public JSONL loader using synthetic data only."""

import json
from pathlib import Path

import pytest

from entailment_lab.datasets import (
    DatasetValidationError,
    EntailmentExample,
    load_jsonl_dataset,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "nli_examples.jsonl"
REQUIRED_FIELDS = ("id", "premise", "hypothesis", "label")


@pytest.fixture
def valid_record() -> dict[str, object]:
    return {
        "id": "example_001",
        "premise": "A dog runs.",
        "hypothesis": "An animal runs.",
        "label": "entailment",
    }


def _write_records(tmp_path: Path, records: list[object]) -> Path:
    path = tmp_path / "examples.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return path


def test_load_fixture_preserves_examples_and_source_order() -> None:
    assert load_jsonl_dataset(FIXTURE_PATH) == [
        EntailmentExample(
            id="fixture_entailment",
            premise="  A dog runs near a caf\u00e9.  ",
            hypothesis="An animal runs.",
            label="entailment",
            metadata={
                "source": "synthetic",
                "phenomenon": "lexical_entailment",
                "details": {"checked": True, "notes": ["caf\u00e9", None, 2]},
            },
        ),
        EntailmentExample(
            id="fixture_contradiction",
            premise="A dog is sleeping.",
            hypothesis="No dog is sleeping.",
            label="contradiction",
        ),
        EntailmentExample(
            id="fixture_neutral",
            premise="A dog runs.",
            hypothesis="The dog is brown.",
            label="neutral",
        ),
    ]


def test_missing_metadata_defaults_are_independent() -> None:
    examples = load_jsonl_dataset(FIXTURE_PATH)
    examples[1].metadata["added"] = True
    assert examples[2].metadata == {}


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_reject_missing_required_field(
    tmp_path: Path, valid_record: dict[str, object], field: str
) -> None:
    del valid_record[field]
    path = _write_records(tmp_path, [valid_record])

    with pytest.raises(DatasetValidationError, match=field) as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
@pytest.mark.parametrize("value", [None, 1, 1.5, True, [], {}])
def test_reject_incorrect_required_field_type(
    tmp_path: Path, valid_record: dict[str, object], field: str, value: object
) -> None:
    valid_record[field] = value
    path = _write_records(tmp_path, [valid_record])

    with pytest.raises(DatasetValidationError, match=field) as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
@pytest.mark.parametrize("value", ["", " \t\n", "\u2003"])
def test_reject_empty_or_whitespace_fields(
    tmp_path: Path, valid_record: dict[str, object], field: str, value: str
) -> None:
    valid_record[field] = value
    path = _write_records(tmp_path, [valid_record])

    with pytest.raises(DatasetValidationError, match=field) as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


@pytest.mark.parametrize("label", ["-", "maybe", "ENTAILMENT", " entailment "])
def test_reject_unsupported_label(
    tmp_path: Path, valid_record: dict[str, object], label: str
) -> None:
    valid_record["label"] = label
    path = _write_records(tmp_path, [valid_record])

    with pytest.raises(DatasetValidationError, match="label") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


@pytest.mark.parametrize("metadata", [None, [], "source", 1, True])
def test_reject_non_object_metadata(
    tmp_path: Path, valid_record: dict[str, object], metadata: object
) -> None:
    valid_record["metadata"] = metadata
    path = _write_records(tmp_path, [valid_record])

    with pytest.raises(DatasetValidationError, match="metadata") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


@pytest.mark.parametrize("record", [None, [], "text", 1, True])
def test_reject_non_object_records(tmp_path: Path, record: object) -> None:
    path = _write_records(tmp_path, [record])

    with pytest.raises(DatasetValidationError, match="object") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


def test_reject_malformed_json_after_valid_record(
    tmp_path: Path, valid_record: dict[str, object]
) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(valid_record) + '\n{"id":\n', encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="JSON") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:2:" in str(caught.value)
    assert isinstance(caught.value.__cause__, json.JSONDecodeError)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_reject_non_json_constants_in_metadata(
    tmp_path: Path, valid_record: dict[str, object], token: str
) -> None:
    path = tmp_path / "invalid.jsonl"
    invalid_record = json.dumps(
        {**valid_record, "id": "example_002", "metadata": {"score": float(token)}},
        allow_nan=True,
    )
    path.write_text(f"{json.dumps(valid_record)}\n\n{invalid_record}\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match=rf"invalid JSON.*{token}") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:3:" in str(caught.value)


def test_reject_duplicate_ids(
    tmp_path: Path, valid_record: dict[str, object]
) -> None:
    path = _write_records(tmp_path, [valid_record, valid_record])

    with pytest.raises(DatasetValidationError, match="duplicate id") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:2:" in str(caught.value)


def test_allow_repeated_pairs_with_distinct_exact_ids(
    tmp_path: Path, valid_record: dict[str, object]
) -> None:
    second_record = {**valid_record, "id": " example_001 "}
    path = _write_records(tmp_path, [valid_record, second_record])

    examples = load_jsonl_dataset(path)

    assert [example.id for example in examples] == ["example_001", " example_001 "]
    assert examples[0].premise == examples[1].premise
    assert examples[0].hypothesis == examples[1].hypothesis


def test_reject_unknown_top_level_fields(
    tmp_path: Path, valid_record: dict[str, object]
) -> None:
    valid_record["sentence1"] = "Unexpected source-specific field"
    path = _write_records(tmp_path, [valid_record])

    with pytest.raises(DatasetValidationError, match="sentence1") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:1:" in str(caught.value)


def test_skip_blank_lines_and_allow_missing_final_newline(
    tmp_path: Path, valid_record: dict[str, object]
) -> None:
    path = tmp_path / "blank_lines.jsonl"
    second_record = {**valid_record, "id": "example_002"}
    path.write_text(
        "\n \t\n" + json.dumps(valid_record) + "\n\n" + json.dumps(second_record),
        encoding="utf-8",
    )

    examples = load_jsonl_dataset(path)

    assert [example.id for example in examples] == ["example_001", "example_002"]


def test_validation_error_uses_physical_line_number_after_blanks(
    tmp_path: Path, valid_record: dict[str, object]
) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(valid_record) + "\n\n \t\n{}\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="id") as caught:
        load_jsonl_dataset(path)

    assert f"{path}:4:" in str(caught.value)


@pytest.mark.parametrize("content", ["", "\n \t\n"])
def test_reject_files_with_no_records(tmp_path: Path, content: str) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="no records") as caught:
        load_jsonl_dataset(path)

    assert str(path) in str(caught.value)


def test_missing_path_propagates(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_jsonl_dataset(tmp_path / "missing.jsonl")


def test_directory_path_propagates(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_jsonl_dataset(tmp_path)


def test_invalid_utf8_propagates(tmp_path: Path) -> None:
    path = tmp_path / "invalid_utf8.jsonl"
    path.write_bytes(b"\xff\n")

    with pytest.raises(UnicodeDecodeError):
        load_jsonl_dataset(path)
