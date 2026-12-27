# Model Inference and Prediction Validation

**Status:** Planned. This specification defines the inference and validation
contract for the [minimal evaluation pipeline](minimal-evaluation-pipeline.md)
and subsequent real-model integrations.

## Goal

Compare open and closed models on the same sentence pairs without confusing
classification errors with formatting mistakes or failed requests. For example,
given a gold label of `entailment`, a prediction of `neutral` is a valid but
incorrect answer. A timeout is not an answer at all.

## Responsibilities

1. The runner loads all examples with the [typed loader](jsonl-dataset-loader.md)
   and selects one adapter, model, prompt version, and output mode per run.
2. The prompt builder receives only the premise and hypothesis from the example.
   Include task instructions and allowed labels, never the gold answer, ID,
   source fields, annotator labels, or other metadata.
3. The adapter sends the prompt with the configured settings. Return the original
   response text and available request metadata, not a predicted label. Do not
   pass the complete dataset record to the adapter.
4. The validator uses the selected mode to return a label or an invalid result.
   It never sees the gold answer and never makes a model call.
5. The runner rejoins the result with the original ID, gold label, and metadata,
   saves one record per example in source order, and computes metrics.

## Adapter Routes

| Route | Implementation target | Verification |
| --- | --- | --- |
| Dummy | Deterministically return `neutral` in the requested format. Allow scripted responses in tests. | First milestone. Exercise the entire pipeline offline. |
| LiteLLM | Use the [Python SDK](https://docs.litellm.ai/docs/) for hosted providers (e.g. OpenAI, Anthropic, Gemini) and compatible local servers (Ollama, LM Studio, llama.cpp, vLLM). | Mock the SDK boundary, then verify each specific endpoint, model, and mode separately. |
| Direct | Run MLX-LM or Hugging Face Transformers in-process, without a server. | Test through a mocked generation boundary. Enable structured mode only with verified constrained decoding. |

These are integration targets, not a list of supported models. Running an MLX
model via LM Studio exercises the server route, not the direct adapter.
LiteLLM handles provider differences. Pydantic defines the response schema and
validates returned data. No LiteLLM proxy, Pydantic AI agent, or second LLM
is required for this single-response task.

## Output Modes

Require an explicit `structured` or `text` selection for a run. Keep task
instructions and sentence formatting fixed across a comparison. Version the
mode-specific answer instructions and validation policy.

### Structured

Request exactly one JSON object with one required field. Reuse the existing
[`Label` type](../../src/entailment_lab/datasets/schema.py) rather than defining
another vocabulary. The proposed Pydantic schema is:

```python
from pydantic import BaseModel, ConfigDict

from entailment_lab.datasets import Label


class NLIPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    label: Label
```

- Check [schema support](https://docs.litellm.ai/docs/completion/json_mode)
  for the selected provider and model (e.g. `supports_response_schema` for
  LiteLLM). Verify the endpoint can enforce the label choices. JSON syntax
  alone, a prompt asking for JSON, or client-side validation is insufficient.
- Reject unsupported or unverified configurations before evaluating examples.
  If the server rejects the constraint, stop with an actionable error. Never
  drop the schema or silently switch to text. The dummy simulates the format.
- Pass the schema to the adapter and independently validate the complete
  response. Reject duplicate keys, missing or extra fields, non-string labels,
  unknown labels, surrounding prose, and malformed JSON. Do not apply text
  normalization or attempt to repair a failed response.

| Response | Result |
| --- | --- |
| `{"label":"neutral"}` | `neutral` |
| `{"label":"Neutral."}` | Invalid |
| `{"label":"neutral","reason":"unclear"}` | Invalid |
| `{"label":"entailment","label":"neutral"}` | Invalid |
| `neutral` | Invalid |

### Text

Ask for exactly one label. Match the **whole response**, ignoring case,
surrounding whitespace, and one optional trailing period. Accept a bare label
or the following complete phrases, with an optional leading `I think `:
`this is neutral`, `this is a contradiction`, `this is an entailment`.
Do not search for label substrings, guess from explanations, or treat a
negated answer as another class. This policy applies only to model responses,
never to dataset labels.

| Response | Result |
| --- | --- |
| `  Entailment  ` | `entailment` |
| `Neutral.` | `neutral` |
| `I think this is a contradiction.` | `contradiction` |
| `I think this is an entailment.` | `entailment` |
| `entailment or neutral` | Invalid |
| `This is not a contradiction.` | Invalid |
| `neutral because the premise is unclear` | Invalid |
| Empty or whitespace only | Invalid |

## Run Integrity

- Disable response caching and model fallbacks. Never retry a completed answer
  to improve its format or correctness. Configure explicit timeouts and a
  bounded retry budget for transient transport failures only. Account for SDK
  retries so independent retry loops do not multiply attempts.
- Record a run ID, dataset hash, software version, adapter, provider, requested
  and returned model identifiers, model revision and quantization when known,
  prompt version, output mode, constraint mechanism, validation policy version,
  decoding settings, seed if applicable, timeout, and retry policy. Never save
  credentials, request headers, or unsanitized provider errors.
- Compare like-for-like runs on the same examples, prompt, output mode, and
  constraint policy. Show different conditions separately. Record actual
  settings rather than silently dropping unsupported options.

## Prediction Records and Scoring

Write UTF-8 JSONL, one record per input example. Link each record to its run
settings. Preserve `raw_output` before any normalization and the original
dataset metadata. Record elapsed request time including retries, attempt count,
input/output tokens, and estimated cost in USD when available. Use `null` for
unavailable values, not zero.

| Status | `predicted_label` | `is_valid` | Interpretation |
| --- | --- | --- | --- |
| `valid` | One canonical label | `true` | Score against the gold label. |
| `invalid` | `null` | `false` | Received an unusable answer, including a refusal or truncated response. Keep the output and reason. |
| `request_error` | `null` | `false` | No model answer after a failed request. Store a sanitized reason and `raw_output: null`. |

Example record for a correct text response:

```json
{"run_id":"demo","id":"example_001","gold_label":"entailment","raw_output":"I think this is an entailment.","predicted_label":"entailment","is_valid":true,"status":"valid","reason":null,"metadata":{"source":"custom"},"latency_ms":12,"attempts":1,"input_tokens":null,"output_tokens":null,"estimated_cost_usd":null}
```

Report total examples, valid answers, invalid answers, and request errors.
Accuracy is correct answers divided by valid plus invalid answers. The invalid
rate uses that same denominator. Invalid answers count as misses for the gold
class. Report errors separately as a fraction of all examples and mark runs
with request errors incomplete. If no answers were received, report answer-based
metrics as unavailable, not zero. Never rank incomplete runs as complete ones.

## Acceptance Checks

1. Offline tests cover all three labels in both modes, the tables above,
   malformed JSON, refusals, truncation, and unchanged raw responses.
2. A spy adapter verifies that two examples with identical sentences but
   different IDs, gold labels, and metadata produce identical model inputs.
3. With mocked endpoints, verify schema forwarding, rejection of unsupported
   modes, no correction calls or fallback, bounded retries, and missing usage
   data. No test requires credentials, a model server, or a downloaded dataset.
4. For one correct, one wrong, one invalid, and one failed request, save four
   records. Report accuracy and invalid rate of 1/3 each, request error rate
   of 1/4, and an incomplete run. Test the all-requests-failed case too.
5. Run `pixi run python -m pytest tests/`. Separately, when the local SNLI
   smoke file exists, verify both dummy modes produce 100 records in order,
   33 correct neutral predictions, 33% accuracy, and no invalids or errors.
   This checks the pipeline, not model quality.
6. Track live compatibility by endpoint, model, and output mode. Real
   integrations follow the offline milestone. Keep paid calls out of automated
   tests and require explicit approval for hosted runs.
