# Entailment Lab

A local-first framework for evaluating open and closed LLMs on semantic relations such as entailment, contradiction, and neutrality.

## Why Entailment Lab

Natural Language Inference (NLI) is a well-established task, but practical tooling for **systematic model evaluation** is still fragmented.

Entailment Lab focuses on engineering usability:

- local-first model evaluation (`Ollama`, `llama.cpp`, custom adapters)
- a common evaluation interface for local models and hosted model APIs
- reproducible runs across datasets, prompts, and decoding settings
- comparable outputs and metrics across models
- extensibility for custom semantic stress tests (negation, quantifiers, temporal reasoning, etc.)

## Scope and Positioning

Entailment Lab does **not** claim to introduce a new task.
It packages NLI-style evaluation into a practical workflow for developers and applied ML teams who need reliable semantic benchmarking for local LLMs.

Given a `(premise, hypothesis)` pair, the model predicts one label:

- `entailment`
- `contradiction`
- `neutral`

## Architecture

The target architecture uses a common dataset format and evaluation workflow so that different models can be compared on the same examples and prompts.

```mermaid
flowchart TD
    sources["Source datasets: SNLI, phenomenon-labeled datasets, custom pairs"]
    prepare["Dataset preparation: convert source fields and select subsets"]
    jsonl["Internal JSONL: id, premise, hypothesis, label, metadata"]
    loader["Typed JSONL loader: validate records and create examples"]
    settings["Run settings: model, prompt, decoding options"]
    runner["Evaluation runner, invoked through the CLI"]
    prompt["Prompt template"]
    adapter["Model adapter interface"]
    local["Local models: Ollama, llama.cpp"]
    hosted["Hosted APIs: open or closed models"]
    parser["Output parser: supported label or invalid output"]
    predictions["Saved predictions: ID, gold label, prediction, raw output, metadata"]
    metrics["Metrics: accuracy, macro-F1, per-label scores, confusion, invalid rate"]
    reports["Reports and error analysis: overall and by semantic phenomenon"]

    sources --> prepare --> jsonl --> loader --> runner
    settings --> runner
    runner -->|"Premise and hypothesis only"| prompt
    prompt --> adapter
    adapter --> local
    adapter --> hosted
    local -->|"Raw response"| parser
    hosted -->|"Raw response"| parser
    parser --> predictions
    runner -->|"IDs, reference labels, metadata"| predictions
    predictions --> metrics --> reports
```

Dataset preparation converts each source into our internal format; the loader validates that format without knowing which dataset it came from. Only the premise and hypothesis enter the model prompt. Reference labels and dataset metadata remain available for scoring and analysis.

Semantic properties such as negation, quantification, or lexical entailment belong in `metadata` when supported by trustworthy dataset annotations. This lets reports compare models by the type of reasoning involved, rather than only by an overall score. SNLI does not provide those phenomenon labels; its 100-example smoke subset checks that the pipeline works.

**Current status:** SNLI download and smoke-set export utilities, the exploration notebook, and the Python package scaffold exist. The typed JSONL loader is the next feature. The runner, prompts, model adapters, parser, metrics, and reports in the diagram are planned. The first complete run will use a dummy adapter before integrating real models.

Implementation specifications:

- [JSONL dataset loader](docs/specs/jsonl-dataset-loader.md)
- [Minimal evaluation pipeline](docs/specs/minimal-evaluation-pipeline.md)

## Core Features (Planned MVP)

- JSONL dataset support for immediate custom benchmarking
- local model adapters (starting with Ollama)
- strict prompt templates for deterministic classification
- robust output parsing with invalid-output tracking
- essential metrics:
  - accuracy
  - macro-F1
  - per-label precision/recall/F1
  - confusion matrix
  - invalid output rate
- saved per-example predictions for error analysis

## Planned Extensions

- Support for  SNLI dataset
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
│   └── specs/
│       ├── jsonl-dataset-loader.md
│       └── minimal-evaluation-pipeline.md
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

## Example CLI (Planned)

```bash
entailment-lab evaluate \
  --model ollama:llama3.1:8b \
  --dataset data/custom/smoke_test.jsonl \
  --prompt strict_zero_shot \
  --output results/predictions/llama3.1-8b-smoke.jsonl
```

```bash
entailment-lab compare \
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

Immediate next steps:

1. implement the typed JSONL dataset loader with validation and fixture-based tests
2. verify the loader against the 100-example smoke dataset
3. add strict label parsing, baseline metrics, and a dummy model adapter
4. connect these components with a runner and minimal `evaluate` CLI
5. integrate real model adapters, starting with Ollama

## License

TBD

## Contributing

Contributions are welcome. If you want to add a new dataset loader, model adapter, or stress-test suite, open an issue with a brief proposal first.
