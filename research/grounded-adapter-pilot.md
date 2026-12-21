# HAL Core grounded-action adapter: offline pilot

**Research only. No default, browser configuration, or deployed weights changed.**

This is an actual parameter update using the existing public, pinned 135M base.
The checkpoint contains only 2,442,240 LoRA parameters. The 134,515,008 base parameters
were frozen and hashed before and after training. In a future merged export the
base architecture stays the same, but this pilot did not merge, quantize, or
run in the shipped browser.

## Held-out CPU result

The independent scorer compared raw completions from the frozen base and the
same base with the trained adapter. Identical prompts, tool-policy text,
greedy decoding and 56-new-token cap. No model-generated actions were executed.

| Fixed metric | Base | Adapter |
|---|---:|---:|
| Exact structured result | 0/37 | 25/37 |
| Valid structured protocol (not an accuracy metric) | 1/37 | 37/37 |
| Supported answers / answer opportunities | 0/13 | 5/13 |
| Unsupported structured answers / attempted structured answers | 1/1 | 2/7 |
| Exact ask or abstain when needed | 0/21 | 18/21 |
| Exact calculator selection and arguments | 0/3 | 2/3 |
| Exact ordinary control completion | 0/16 | 1/16 |

A 0/0 unsupported-answer entry means no structured answer attempts, not proven
factuality. Malformed/unstructured messages still fail the task; not every
unsupported statement in free prose is captured by the structured-claim
metric. Source IDs alone do not prove support; values and expected
attribution must both match. Case-level results are preserved offline.

### By audited capability

| Held-out family | Base | Adapter |
|---|---:|---:|
| grounding | 0/7 | 1/7 |
| abstain | 0/18 | 18/18 |
| ask | 0/3 | 0/3 |
| context | 0/6 | 4/6 |
| tool | 0/3 | 2/3 |

The adapter held correctly on all 18 missing/conflicting/offline cases, but
abstained on all six direct note lookups and all three clarification cases.
Two candidate answer attempts failed the exact claim check because they
returned `13m` instead of `13 m`, and `" fern"` instead of `"fern"`.
Those are exact-value formatting misses, not fabricated facts.

The ordinary exact check was at the floor for the base. Raw controls still
show real regressions: the base knew the first letter of “melon” was “m”
and the opposite of “hot” was “cold”; the adapter gave “mel” and “lukewarm.”
Across the earlier untouched raw behavior fixture, strict was 1/16 → 1/16
but the model lost the one grounded success and gained one multi-turn success.
The separate expected-target mention diagnostic fell from 8/11 to 5/11;
mentioning the target is not correctness.
This second A/B used the same native CPU base, raw prompts, and 32-new-token cap.
Neither test establishes broad all-domain chat quality, real retrieval accuracy,
browser quantization parity, or performance on a device.

## Provenance

- [Public base revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac),
  base file SHA-256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
- Fixed data SHA-256 `3ff6f40b9652d11fcaffd84da421711dc28fdc9aeb0a51f0c96255d2dd51e510`: 128 synthetic training records,
  37 audit records from a distinct scenario domain and 16 ordinary controls.
  Exact entities, calculator inputs and prompts are disjoint. Audit and
  control records were not used for weight updates, stopping, or sweeps.
- CPU, float32 compute, seed 24017, rank 8,
  72 AdamW updates, batch 2, learning rate 0.0004.
  First optimizer update changed the adapter tensor digest, with loss 1.591039
  and gradient norm 2.021791. Different training batches vary;
  training loss is not the success metric.
- Adapter safetensors: 9,823,216 bytes; SHA-256 `51fce0d9dc4e4d81e46cc9db7d77e26d080c19ca7e90db9ee54e7a185f345db7`.
  Reloading into a fresh pinned base reproduced 3 exact trial
  outputs. No adapter tensors are added to Git in this review.

## Reproduce without a hosted job

From the repository, use the CPU-only PyTorch wheel and the dependency list
in `research/grounded-adapter-requirements.txt`. Obtain the exact public
checkpoint and tokenizer files once, verify the base SHA above, and point
`BASE` at the local folder. Use the fixed `grounding-tool-v1.jsonl` fixture
and its independent scorer. The scripts do not fetch models or run tools.

```sh
python -B research/train_grounded_adapter.py --base "$BASE" --data "$FIXTURE" --out "$OUT"
python -B research/grounding_score.py --fixture "$FIXTURE" \
  --baseline "$OUT/predictions-baseline.jsonl" --predictions "$OUT/predictions-adapter.jsonl"
python -B research/eval_grounded_adapter_legacy.py --base "$BASE" \
  --adapter "$OUT/adapter" --fixture "$LEGACY_FIXTURE" --out "$OUT/legacy"
python -B -m unittest discover -s research -p test_grounded_adapter_scoring.py
```

Production decision: leave the existing default untouched. Test additional
question families, actual source retrieval, useful answer coverage and ordinary
behavior with a fresh blind set. Then compare the same model plus host tools
against any adapter, and replay identical inputs through the real quantized
browser worker before discussing a rollout.
