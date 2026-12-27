# Entailment Lab

A local-first framework for evaluating open and closed LLMs on semantic relations such as entailment, contradiction, and neutrality.

## Why Entailment Lab

Natural Language Inference (NLI) is a well-established task, but practical tooling for **systematic model evaluation** is still fragmented.

Entailment Lab focuses on engineering usability:

- local-first evaluation with model servers or direct inference on the same machine
- a common evaluation interface for local models and hosted model APIs
- reproducible runs across datasets, prompts, and decoding settings
- comparable outputs and metrics across models
- extensibility for custom semantic stress tests (negation, quantifiers, temporal reasoning, etc.)

## Scope and Positioning

Entailment Lab does **not** claim to introduce a new task.
It packages NLI-style evaluation into a practical workflow for developers and applied ML teams who need comparable semantic evaluations of local and hosted LLMs.

Given a `(premise, hypothesis)` pair, the model predicts one label:

- `entailment`
- `contradiction`
- `neutral`

## Architecture

The target architecture uses a common dataset format and evaluation workflow so that different models can be compared on the same examples and prompts.

![SNLI examples pass through the exporter and loader. The planned runner sends sentence pairs to a dummy, LiteLLM, or direct adapter. Structured or text validation produces predictions that rejoin reference labels for scoring.](docs/diagrams/evaluation-pipeline.svg)

Each arrow means **the output of one stage becomes input to the next**. Boxes are labeled as files, code, or in-memory data. Solid green borders mark implemented components; dashed amber borders mark planned components. The diagram describes data flow: these steps are currently invoked separately, and there is no complete evaluation command yet.

The diagram is an SVG image so it displays in standard Markdown previews without a Mermaid renderer. Open [the full-size diagram](docs/diagrams/evaluation-pipeline.svg) to inspect it more closely.

Dataset preparation converts each source into our internal format; the loader validates that format without knowing which dataset it came from. Only the premise and hypothesis enter the model prompt. Reference labels and dataset metadata remain available for scoring and analysis.

Semantic properties such as negation, quantification, or lexical entailment belong in `metadata` when supported by trustworthy dataset annotations. This lets reports compare models by the type of reasoning involved, rather than only by an overall score. SNLI does not provide those phenomenon labels; its 100-example smoke subset checks that the pipeline works.

**Implemented:** SNLI download and smoke-set export, the exploration notebook, package scaffold, and typed JSONL loader with fixture-based tests. Everything from the evaluation runner onward is planned.

### Model Inference and Prediction Validation (Planned)

The runner will build a versioned prompt and select **one adapter per run**. All adapters return the original response for the same validation and scoring code.

| Route | Intended use |
| --- | --- |
| Dummy | Exercise the entire pipeline offline with predictable responses. No credentials or model downloads. |
| LiteLLM Python SDK | Use one interface for hosted providers such as OpenAI, Anthropic, and Gemini, and compatible local servers such as Ollama, LM Studio, llama.cpp, and vLLM. Verify each model and endpoint before claiming support. |
| Direct local inference | Run MLX-LM or Hugging Face Transformers in Python without a server. MLX models served through LM Studio use the API route instead. |

Select one output mode before the run:

- **Structured:** Request a JSON object such as `{"label":"neutral"}` using a supported schema constraint. Pydantic checks the response against the same three labels as the dataset. A valid label can still be wrong.
- **Text:** Ask for one label. Accept minor formatting differences and a short list of explicit phrases. For example, `Neutral.` and `I think this is a contradiction.` count as answers. `entailment or neutral` and `not neutral` are invalid.

Keep the raw response, parsed label, and status. Invalid answers count against accuracy. Report request failures separately. Never silently change models or output modes, or ask a model to fix an answer. Compare runs using matching prompts and output constraints.

See the implementation specifications:

- [JSONL dataset loader](docs/specs/jsonl-dataset-loader.md)
- [Model inference and prediction validation](docs/specs/model-inference-and-prediction-validation.md)
- [Minimal evaluation pipeline](docs/specs/minimal-evaluation-pipeline.md)

## SNLI Example Flow

The current concrete path is:

```text
Raw SNLI -> smoke-set exporter -> 100-example JSONL -> loader -> evaluator (planned)
```

| Stage | What it is | What happens |
| --- | --- | --- |
| Raw SNLI | Source file: `data/raw/snli/snli_1.0_train.jsonl` | Supplies the original sentence pairs, reference labels, and source metadata. |
| Smoke-set exporter | Preparation code: [`utils/export_snli_smoke_test.py`](utils/export_snli_smoke_test.py) | Selects 100 examples deterministically and converts the source fields into our internal format. |
| 100-example JSONL | Generated file: `data/custom/snli_smoke_test.jsonl` | Stores one example per line, with 34 entailment, 33 contradiction, and 33 neutral examples. |
| Loader | Application code: [`load_jsonl_dataset`](src/entailment_lab/datasets/jsonl_loader.py) | Reads and validates every record, then returns a list of `EntailmentExample` Python objects. |
| Evaluator | Planned application code | Sends each premise and hypothesis to a model, parses its prediction, and compares it with the reference label. |

For example, the arrow from **JSONL to loader** means that the loader reads a file. The arrow from **loader to evaluator** means that the evaluator receives Python objects in memory, not another generated file.

The exporter translates SNLI fields as follows:

| SNLI field | Internal field |
| --- | --- |
| `sentence1` | `premise` |
| `sentence2` | `hypothesis` |
| `gold_label` | `label` |
| `pairID` | `metadata.source_pair_id` |
| `captionID` | `metadata.caption_id` |

It also assigns a new `id` to each smoke example and retains source information in `metadata`. The reference label is the expected answer for scoring; it is never part of the model input.

**The 100-example limit belongs to the exporter, not the loader.** The loader reads all records in whichever internal-format file it receives and holds the resulting list in memory. A full SNLI split could use the same loader after conversion, provided it fits in memory. Raw SNLI cannot be passed directly to this loader because its field names differ.

SNLI is our first source dataset. Other datasets will have their own preparation step and reuse the same loader and evaluation pipeline. Phenomenon-level comparisons will require trustworthy semantic annotations; the SNLI smoke set is for checking the software, not ranking models.

To generate the smoke files from the repository root:

```bash
pixi run download-snli
pixi run python utils/export_snli_smoke_test.py
```

The exporter writes both `data/custom/snli_smoke_test.jsonl` and the Hugging Face upload copy at `data/hf/snli-smoke-test/train.jsonl`. It does not upload anything. Generated datasets stay under the Git-ignored `data/` directory.

## First Offline Milestone (Planned)

Run the existing loader, a versioned zero-shot prompt, a deterministic dummy adapter, and both validation modes through one CLI. Save one prediction per example and report accuracy, macro-F1, per-label precision/recall/F1, a confusion matrix, and invalid output rate.

## Planned Extensions

- verify LiteLLM endpoints and direct adapters with the same prediction contract
- track latency, token usage, and estimated cost when available
- preparation and evaluation of larger dataset subsets beyond the SNLI smoke set
- Prompt suite comparisons (zero-shot / few-shot / strict JSON)
- robustness slices (negation, lexical overlap traps, quantifiers)
- report generation (Markdown + plots)
- CI regression checks for model updates

## Repository Layout (Target)

```text
entailment-lab/
├── README.md
├── pyproject.toml
├── docs/
│   ├── diagrams/
│   │   └── evaluation-pipeline.svg
│   └── specs/
│       ├── jsonl-dataset-loader.md
│       ├── minimal-evaluation-pipeline.md
│       └── model-inference-and-prediction-validation.md
├── configs/
│   ├── models.yaml
│   ├── datasets.yaml
│   └── prompts.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── custom/
├── results/
│   ├── predictions/
│   ├── metrics/
│   └── reports/
├── src/
│   └── entailment_lab/
│       ├── cli.py
│       ├── datasets/
│       ├── models/
│       ├── prompts/
│       ├── runners/
│       ├── metrics/
│       └── reporting/
└── tests/
```

## Example Internal Data Format

Each line of a JSONL file must contain one complete JSON object.

```json
{"id": "example_001", "premise": "John is slicing vegetables in the kitchen.", "hypothesis": "John is slicing vegetables.", "label": "entailment", "metadata": {"source": "custom", "phenomenon": "subsentence"}}
```

## Load a Dataset

The loader accepts files in the internal JSONL format above and returns validated `EntailmentExample` objects in source order:

```python
from pathlib import Path

from entailment_lab.datasets import load_jsonl_dataset

examples = load_jsonl_dataset(Path("data/custom/snli_smoke_test.jsonl"))
print(len(examples))
print(examples[0].premise)
```

The example uses the locally generated smoke dataset. Raw SNLI files need conversion to the internal format first. Invalid records raise `DatasetValidationError` with the path, line number, and reason. Blank lines are skipped; empty datasets, duplicate IDs, and unknown top-level fields are rejected. See the [loader specification](docs/specs/jsonl-dataset-loader.md) for the complete contract.

Run the automated tests, which use small synthetic fixtures and do not require downloaded datasets:

```bash
pixi run python -m pytest tests/
```

## Example CLI (Planned)

```bash
pixi run entailment-lab evaluate \
  --model dummy \
  --dataset data/custom/snli_smoke_test.jsonl \
  --output-mode structured \
  --output results/predictions/dummy-smoke.jsonl
```

```bash
pixi run entailment-lab compare \
  --results results/predictions/*.jsonl \
  --metric macro_f1
```

## Evaluation Philosophy

- prioritize **macro-F1** and confusion analysis over raw accuracy alone
- never silently drop malformed model outputs
- keep prompts explicit and constrained to reduce parser ambiguity
- treat benchmark runs as versioned artifacts for reproducibility

## Getting Started

This repository is currently in bootstrap phase.

### Pixi + Notebook

Install the environment and start Jupyter from Pixi:

```bash
pixi run lab
```

If you are opening the notebook from an editor such as VS Code and do not see the project environment in the kernel picker, register the Pixi interpreter as a named kernel:

```bash
pixi run install-kernel
```

After that, select `Python (entailment-lab)` as the notebook kernel.

## License

TBD

## Contributing

Contributions are welcome. If you want to add a new dataset loader, model adapter, or stress-test suite, open an issue with a brief proposal first.
