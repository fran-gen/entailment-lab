# Agent Guide

## Project Purpose

Entailment Lab evaluates open and closed language models on semantic relations
between a premise and a hypothesis. The supported labels are `entailment`,
`contradiction`, and `neutral`. Comparable, reproducible results and useful error
analysis matter more than adding many integrations at once.

The repository is in bootstrap phase. Read the current code before assuming a
planned feature exists. The README includes a target layout and planned commands.

## Working With the User

- Follow the requested scope. When the user asks for guidance one step at a time,
  explain the next step and let them implement it. When asked to implement,
  complete the change and verify it.
- Inspect relevant files and `git status` before editing. Preserve existing work.
- Keep changes focused; avoid unrelated refactors, notebook execution, or data
  regeneration.
- Keep feature specifications in `docs/specs/`, version them alongside the code,
  and update them when requirements or behavior change.
- Before finishing, state what changed, what was verified, and any remaining
  issue. Distinguish checks actually run from suggested commands.

## Environment and Packaging

- Use Pixi for Python execution, dependency management, and development commands.
  Run commands from the repository root unless otherwise documented.
- The intended development interpreter is Python 3.14. Check the actual version
  with `pixi run python --version`.
- Keep the interpreter constraint in `pixi.toml` compatible with `requires-python`
  in `pyproject.toml`. At the time this guide was added, `pyproject.toml` still
  declares `>=3.11,<3.13`; resolve that mismatch when working on packaging.
- `pyproject.toml` defines package metadata, Hatchling build configuration, and
  runtime dependencies. `pixi.toml` defines the development environment and tasks.
  Pixi's `[pypi-dependencies]` section belongs in `pixi.toml`.
- Keep the local package installed in editable mode. The distribution name is
  `entailment-lab`; the Python import is `entailment_lab`.
- Declare libraries needed by installed package code in
  `[project].dependencies`, even if Pixi already provides them. Keep notebook and
  test tools in the development environment.
- Use Pixi to update dependencies and regenerate `pixi.lock`. Do not hand-edit
  the lockfile or use ad hoc global `pip install` commands.
- Prefer the standard library when sufficient. Add dependencies for a concrete
  need, and do not introduce another environment manager.

## Code Structure and Style

- Put reusable application code in `src/entailment_lab/`, tests in `tests/`,
  dataset utilities in `utils/`, and exploratory work in `notebooks/`.
- Keep dataset loading, prompt construction, model access, parsing, metrics, and
  orchestration separate as they are implemented. Avoid speculative frameworks.
- Use explicit type annotations for public functions and data models, built-in
  collection types, and a shared label type such as a `Literal` or enum.
- Prefer small functions and simple dataclasses. Use `default_factory` for
  mutable dataclass defaults. Type annotations do not replace runtime checks.
- Use `pathlib.Path`, context managers, and explicit UTF-8 for text files. Accept
  paths as arguments rather than depending on an absolute machine-specific path.
- Keep imports free of side effects: no downloads, model calls, file writes, or
  environment setup during import.
- Raise specific exceptions with actionable messages. Catch only errors that can
  be handled meaningfully; preserve the original cause when wrapping an error.
- Explain non-obvious decisions with short comments or docstrings. Follow the
  existing style and configured tools; do not add tools solely for formatting.

## Dataset Contract and Validation

- The internal JSONL format contains one object per line with `id`, `premise`,
  `hypothesis`, `label`, and optional `metadata`.
- Validate that required text fields are nonempty strings, labels belong to the
  supported set, and supplied metadata is an object. Default absent metadata to
  an empty dictionary and preserve nested metadata.
- Treat input JSON as untrusted data. Check its structure before accessing fields;
  do not assume a parsed JSON value is an object.
- Errors should identify the file, one-based line number, and offending field or
  validation rule. Reject malformed records rather than silently dropping them.
- Define and test policies for blank lines, duplicate IDs, empty files, and extra
  fields. Do not silently coerce incorrect types or unknown gold labels.
- Preserve sentence text, IDs, source labels, and provenance. Keep source-specific
  cleanup, such as filtering SNLI's `-` label, in dataset preparation utilities.
- Keep the loader general: do not hard-code smoke-set counts into its validation.
- Phenomenon and difficulty annotations require evidence or explicit curation.
  Do not infer difficulty from the class label, or describe a single annotation
  as annotator agreement. Existing generated tags are not gold semantic labels.

## Evaluation Integrity

- Send only the intended task input to models. Gold labels, annotator labels,
  source pair IDs, and metadata that reveal the answer must stay out of prompts.
- Preserve raw model output alongside the parsed label and validity status.
  Invalid outputs must remain visible and count in evaluation totals.
- Define metric denominators and zero-division behavior explicitly. Include all
  three labels in macro-F1 and record the confusion-matrix label order.
- Separate transport failures from invalid model responses. Network adapters need
  explicit timeouts and bounded retries; do not turn failures into valid labels.
- Record dataset identity or hash, model identifier, prompt version, decoding
  settings, sampling seed when applicable, and software version for saved runs.
- Keep sampling deterministic. Respect official dataset splits and shared source
  groups when creating custom splits, to prevent related examples leaking across
  development and evaluation sets.
- The smoke set checks pipeline behavior, not model ranking or broad semantic
  ability. Phenomenon-based scoring needs datasets with trustworthy annotations.

## Testing and Verification

- Tests must run without ignored local datasets, network access, credentials,
  model servers, or paid APIs. Use small synthetic fixtures under
  `tests/fixtures/` and temporary files for malformed inputs and outputs.
- For the loader, cover all labels, metadata preservation, invalid JSON,
  non-object rows, missing fields, wrong types, unsupported labels, and the
  documented edge-case policies. Check useful error context.
- Test behavior and public contracts rather than private implementation details.
  Mock external model services at their boundary when adapters are added.
- Pytest is configured in `pyproject.toml`, but is not yet a declared Pixi
  dependency. Add it through Pixi when introducing tests.
- Run focused tests during development, then the available suite for the change:

  ```bash
  pixi run python -m pytest tests/
  ```

- Verify editable installation when packaging changes:

  ```bash
  pixi run python -c "import entailment_lab; print(entailment_lab.__file__)"
  ```

- When implementing the loader, separately check the local smoke file, if present:
  `data/custom/snli_smoke_test.jsonl` must load as 100 examples with 34 entailment,
  33 contradiction, and 33 neutral. Use the new loader for this check. If the file
  is absent, report that the optional check was not run.
- Run `git diff --check` before handoff. Report unavailable tooling or checks
  honestly; do not claim success from inspection alone.

## Data, Credentials, and Git

- Keep `.env`, tokens, downloaded `data/`, generated `results/`, and `.pixi/` out
  of commits. Never print credentials or include them in fixtures.
- Keep reusable fixtures under `tests/fixtures/`, outside ignored `data/`.
- Preserve upstream dataset attribution, license notices, and provenance when
  preparing subsets. Code licensing and dataset licensing are separate concerns.
- Publishing datasets, running paid evaluations, and other external writes need
  to be within the user's explicit request.
- Do not stage, commit, push, amend, or change branches unless requested. If asked
  for commands to copy, provide commands without executing them.
- Stage explicit paths and inspect staged changes. Respect user-supplied branch
  names and commit-message wording. Never force-add private notes or secrets.
- Never discard unrelated work or rewrite shared history without an explicit
  request. Use non-interactive Git commands.
