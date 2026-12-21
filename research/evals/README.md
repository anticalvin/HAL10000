# HAL Core held-out behavior and efficiency check

This is a local release screen, not a new model or a deployment command. HAL's
default remains SmolLM2-135M-Instruct q4. The 26 hand-written synthetic prompts
here were not taken from FORGE's training or its procedural Python benchmark.
Cases distinguish selection from audit splits. Freeze a fresh audit set after
choosing any candidate to avoid optimizing for this public fixture.

## Baseline at `0cb498d`

The same public [SmolLM2-135M-Instruct revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac/onnx)
ran with Transformers.js 3.5.2, Node CPU (two inference threads), greedy decoding
and a 32-new-token cap. No HAL prompt scaffolding, retrieval or tool execution
was added to the weight comparison. Warm timings came from one run of 16 prompts
per export after a separate warm-up; they are not a browser or GPU benchmark.

| Proof | Baseline q4 | Alternate q8 |
|---|---:|---:|
| ONNX graph bytes | 182,068,553 | 137,147,981 |
| Strict behavior passes | 0/16 | 0/16 |
| Expected target appeared, closed-form cases only | 6/11 | 10/11 |
| Warm median / p95 request, ms | 632.55 / 941.77 | 430.57 / 808.73 |
| Tokens generated in measured requests | 346 | 213 |

“Expected target appeared” is a separate diagnostic, not correctness: a reply
can mention the target and still say something wrong or fail the exact-answer
contract. Likewise, q8 used fewer tokens; its shorter request time does not
establish faster generation or better end-user answers. Both failed all five
strict grounding cases, and both failed the full screen. **Do not switch the
default on this result.** This q8 export is the same public model, not the
fine-tuned FORGE artifact.

The separately instrumented actual browser planner matched 9/10 route fixtures.
The existing planner incorrectly selected research for “Compare the two designs
I described without searching the web.” The inspection did not run its plan
and external requests were blocked. That is an app-routing finding, not model
behavior. Synthetic note IDs test attribution and missing information; this
does not assess real retrieval quality, broad reasoning or all hallucinations.

The original [FORGE experience run](https://github.com/anticalvin/HAL10000/actions/runs/50854172398)
reported 16/48 baseline and 48/48 after training on a narrow procedural Python
benchmark. That is a real weight-training result on that task family. It is
not part of this independently measured q4/q8 comparison and does not establish
general HAL answer quality. No weights or large artifacts are checked in.

## Reproduce offline after obtaining public inputs

Use Python 3 and Node.js; install `@huggingface/transformers@3.5.2` in a scratch
directory. Install Playwright with local Chromium for the independent router
probe. Download the pinned model's config/tokenizer JSON files and the two
ONNX exports to `$MODELS/HuggingFaceTB/SmolLM2-135M-Instruct/`, preserving the
`onnx/` subdirectory. The scripts do not fetch models. Verify local graphs:

- `onnx/model_q4.onnx`: `933577110303a2964096d19b6f15d3b4639bef7f99481ac0b61d9f3ad72f392a`
- `onnx/model_quantized.onnx`: `ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39`

Set `HAL_TRANSFORMERS_MODULE` and `HAL_PLAYWRIGHT_MODULE` to local module entry
paths if they are not resolvable normally. Set `CHROME` to a local executable
if needed. Use new result paths in an existing temporary directory:

```sh
F=research/evals/hal-core-behavior-v1.jsonl
ID=HuggingFaceTB/SmolLM2-135M-Instruct
REV=12fd25f77366fa6b3b4b768ec3050bf629380bac
python3 -B -m unittest discover -s research -p test_core_quality_gate.py -v
node tests/quality-route-probe.mjs "$F" "$OUT/routes.json"
node research/run_core_local.mjs "$F" "$MODELS" "$ID" "$REV" q4 "$OUT/q4.json"
node research/run_core_local.mjs "$F" "$MODELS" "$ID" "$REV" q8 "$OUT/q8.json"
python3 -B research/core_quality_gate.py "$F" \
  --routes "$OUT/routes.json" --baseline "$OUT/q4.json" --candidate "$OUT/q8.json"
```

The scorer checks exact fixture ID/byte provenance, complete distinct case
records, the same pinned foundation and inference settings, source IDs and
missing-source behavior, context retention, and paraphrase consistency. A
positive offline screen still cannot deploy. Require fresh blind prompts,
browser runtime compatibility, real-source/tool checks and a device run before
promoting any new export.
