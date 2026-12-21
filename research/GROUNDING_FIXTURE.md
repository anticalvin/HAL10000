# First same-weight grounding and tool pilot

The source ledger is fictional and the expected outputs are deterministic. Nothing here comes from a person's chats, external article or live tool. This is a practice specimen for the local 135M candidate, not training a model to know real-world facts. The model returns a **proposal**, not permission or a tool runner. HAL's existing policy/allowlist still owns execution and citation rendering.

| Split | Rows | Purpose |
| --- | ---: | --- |
| `train` | 128 | Grounding (32: one-source lookup + trusted local result), abstention (48: missing, conflicting, or no web), correction (16), ask (16), calculator choice and args (16) |
| `audit` | 37 | Same capabilities on new entities, separately worded dispatch packets, different numeric arguments, and some reversed evidence order. Never update weights or choose training steps with this split. |
| `control` | 16 | Exact ordinary chat, simple language, and basic arithmetic without the JSON contract or sources. Report row-level regressions, not only the net score. |

The audit has 7 factual/verified-result answers, 18 abstentions, 6 corrections, 3 clarification targets, and 3 tool calls. Keep the denominator visible, particularly for tool/ask. New entity names, wording/record layout and expressions are held out, not entirely new task semantics. Once audited more than once, treat this as a regression set and freeze a new blind set before claiming generalization. No model quality is implied by a passing fixture integrity test.

## Trainer handoff

File: `research/fixtures/grounding-tool-v1.jsonl` (UTF-8, LF; CRC32 `5620d179`, SHA-256 `3ff6f40b9652d11fcaffd84da421711dc28fdc9aeb0a51f0c96255d2dd51e510`).

Every row has `id`, `split`, `group`, `scenario`, `input` (for independent verification), `messages` (native system/user/assistant chat turns), and `expected`. Pass **messages only** to the existing native model chat template. In `train`, the target is one exact JSON object: `json.dumps(row["expected"], ensure_ascii=False, separators=(",", ":"))`. Mask the prompt tokens and supervise the output and turn-end only. Control targets are literal strings; they are evaluation, not training data. The previous assistant turns in correction records are short acknowledgments, not trainable steps. Do not pass grading metadata, labels, private data, or hidden reasoning as context.

Examples by output contract:

- Answer: `{"action":"answer","answer":"violet","evidence_ids":["S1"]}`. When using the latest correction or trusted local operation result, the array is empty.
- Refuse to guess: `{"action":"abstain"}`.
- Ask when the referenced entity is ambiguous: `{"action":"ask"}`.
- Propose an allowed calculator invocation: `{"action":"tool","tool":"calculator","args":{"expression":"7 * 9"}}`. The evaluator only compares it; it never runs model-proposed strings.

## Reproducible checks and A/B scoring

Run from the repository root. No model, credentials, Python packages or network are required for these commands.

```sh
python3 research/grounding_fixture.py --check
python3 research/grounding_score.py
python3 -m unittest discover -s tests -p 'test_grounding_fixture.py'
```

For each model, write one `{"id":"...", "output":"<raw decoded response>"}` JSONL row for **every** `audit` and `control` ID only. Do not coerce the model's response into valid JSON before scoring. Use identical chat template, seeds, generation budget and greedy settings before vs after. The evaluator rejects missing, leaked or duplicate input rows and separates exact answers with usable citations, invalid protocol, unsupported structured claims, correct holds or questions, and canonical tool arguments.

```sh
python3 research/grounding_score.py --baseline baseline-predictions.jsonl \
  --predictions candidate-predictions.jsonl
```

Track exact audit pass count alongside the hold, answer and tool denominators. Malformed text is a protocol failure; this scorer does not try to semantically judge prose hallucinations. Check both unsupported structured-answer count and invalid protocol count. A base/candidate comparison with a failing held-out family or an ordinary completion regression is research evidence, **not** permission to change the default model. Keep the adapter, raw predictions, weight-delta proof and run configuration distinct; don't commit weight blobs or provider credentials.
