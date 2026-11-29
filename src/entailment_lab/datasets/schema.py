"""Types shared by dataset loading and evaluation."""

from dataclasses import dataclass, field
from typing import Literal

type Label = Literal["entailment", "contradiction", "neutral"]

VALID_LABELS: tuple[Label, ...] = ("entailment", "contradiction", "neutral")


@dataclass
class EntailmentExample:
    """A sentence pair and its reference label, validated when loaded from JSONL."""

    id: str
    premise: str
    hypothesis: str
    label: Label
    metadata: dict[str, object] = field(default_factory=dict)
