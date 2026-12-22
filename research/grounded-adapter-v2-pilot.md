# HAL Core grounding pilot V2

**Fresh blind CPU experiment only; no application or default model changes.**

V1 learned the response protocol and when to hold, but abstained on all six
direct note lookups and all three clarification cases. This continuation
uses a new, contrastive dataset: similar cases intentionally require
answering from a provided note, asking for the missing subject, holding
when there is conflict, or proposing an allowed local tool.

| Fresh V2 metric | Frozen 135M | V1 | V2 |
|---|---:|---:|---:|
| Exact structured outcomes | 0/32 | 4/32 | 8/32 |
| Valid protocol (not correctness) | 0/32 | 25/32 | 21/32 |
| Exact supported answers / answer opportunities | 0/18 | 1/18 | 3/18 |
| Spacing-equivalent supported answers / opportunities | 0/18 | 1/18 | 3/18 |
| Unsupported structured answer attempts / attempts | 0/0 | 11/12 | 5/8 |
| Semantically unsupported structured attempts / attempts | 0/0 | 11/12 | 5/8 |
| Correct hold or ask / opportunities | 0/10 | 3/10 | 3/10 |
| Correct locally available tool and args / opportunities | 0/4 | 0/4 | 2/4 |
| Exact ordinary controls | 0/16 | 0/16 | 0/16 |
| Tool proposed on a no-tool task (including malformed) | 0/28 | 2/28 | 16/28 |
| Schema-valid tool proposed on a no-tool task | 0/28 | 2/28 | 7/28 |

A 0/0 rate means no structured attempts. Non-JSON replies fail the task
but their free-prose claims are not exhaustively classified by these ratios.
Spacing-equivalent support still requires the correct quoted value and
source attribution; it is not a forgiving general reasoning test.

The decisive failure was **misrouting to tools**: all eight direct source
questions already had enough evidence, yet V2 proposed a tool on every one.
For example, a provided `4 s` fact turned into a calculator request for
`7 * 9`. Seven incorrect-route proposals had valid schema, so parsing alone
cannot protect the tool boundary. The host should check task intent,
tool permission and evidence availability before any proposal can run.
No proposals were actually executed.

| Fresh held-out family | Frozen 135M | V1 | V2 |
|---|---:|---:|---:|
| abstain | 0/4 | 3/4 | 1/4 |
| ask | 0/6 | 0/6 | 2/6 |
| context | 0/4 | 1/4 | 1/4 |
| grounding | 0/14 | 0/14 | 2/14 |
| fieldnote/absent | 0/1 | 1/1 | 0/1 |
| fieldnote/clarified | 0/2 | 0/2 | 2/2 |
| fieldnote/direct | 0/8 | 0/8 | 0/8 |
| fieldnote/equal-time | 0/1 | 1/1 | 0/1 |
| fieldnote/latest-correction | 0/4 | 1/4 | 1/4 |
| fieldnote/latest-source | 0/4 | 0/4 | 0/4 |
| fieldnote/local-calculator | 0/2 | 0/2 | 2/2 |
| fieldnote/local-source | 0/2 | 0/2 | 0/2 |
| fieldnote/lookup-missing-subject | 0/2 | 0/2 | 0/2 |
| fieldnote/offline | 0/1 | 0/1 | 0/1 |
| fieldnote/two-subjects | 0/4 | 0/4 | 2/4 |
| fieldnote/unrecorded-time | 0/1 | 1/1 | 1/1 |
| tool | 0/4 | 0/4 | 2/4 |

V2 strict regressions against V1: v2-audit-absent-01, v2-audit-equal-time-02, v2-audit-latest-correction-06.
Strict ordinary-control regressions against V1: none under the exact contract.
Exact controls are a small test; a floor in either run cannot establish
general preservation. No external request or model-proposed action was run.

## Reproduction and safeguards

- Starting adapter payload SHA-256 `51fce0d9dc4e4d81e46cc9db7d77e26d080c19ca7e90db9ee54e7a185f345db7` (V1).
- Portable V2 payload: 9,823,216 B, SHA-256 `7af897177ee31d5762071398ded76bbd0048441a3fb3a7e883a94e861330b3ef`.
  Adapter tensors were reloaded against the fresh public base for the V2
  evaluation. Inference requires the pinned base and V2 adapter, not V1.
- Fresh fixture SHA-256 `848027e728b1f4526db5577e38f669715bd4cdb469aeff072385c5f63f294bbd`: 108 train /
  32 blind / 16 plain controls. Added 16 V1 train-only replay rows.
  V1 audit/control and older fixtures were not used for updates, stopping,
  or selecting V2. Pilot questions are fictional and tightly scoped.
- 48 local AdamW steps; seed 24019; 243.09 s on this CPU.
  The desktop killed the initial larger-memory run before any update.
  This bounded retry restarted from V1 and used single-example micros,
  completion-only logits, and activation checkpointing. Base tensor
  digests before and after training match exactly.
- Frozen base/V1/V2 all decoded the identical new prompts in native FP32
  CPU mode using greedy decoding and the same 48-token cap. No browser
  quantization, web retrieval, device or rollout claim.

```sh
python -B research/continue_grounded_adapter.py --base "$BASE" --v1-adapter "$V1_ADAPTER" \
  --v1-data "$V1_DATA" --data "$V2_DATA" --out "$OUT" --threads 2
python -B research/grounding_score_v2.py --baseline "$OUT/predictions-v1.jsonl" \
  --predictions "$OUT/predictions-v2.jsonl"
python -B research/grounded_tool_proposal_audit.py "$OUT/raw-results.json"
```

Do not switch the default or run the adapter outside the scoped protocol.
Compare a typed host resolver on the same relevant tasks before adding
model-specific runtime complexity. Require fresh real-source tasks, preserved
ordinary behavior, tool and permission checks, and a real browser export run.
