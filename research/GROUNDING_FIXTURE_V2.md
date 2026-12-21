# V2: answer from the record, clarify, or hold

V1's actual 135M adapter improved exact structured output (0/37 to 25/37), but selected none of six direct source answers or three clarifications. That finding motivates this **new** dataset. No V1 held-out or control row was reused as V2 training. The fixtures intentionally share the action protocol. V1 files and exact scoring are unchanged; V1 audit/control remain evaluation only.

This is fictional short-text data, not current factual knowledge, an authorization policy, or a live tool integration.

| Split | Content |
| --- | --- |
| **108 train** | 12 direct extractions, 12 timestamp-selected records, 12 replies after clarification, 12 corrected user facts, 24 questions for missing subjects/ambiguity, 12 justified abstentions, 12 local source proposals, 12 calculator proposals. |
| **32 new audit** | 8 direct extractions, 4 timestamp-selected records, 2 replies after clarification, 4 corrected user facts, 6 questions for unclear subjects, 4 holds, 2 source and 2 calculator proposals. |
| **16 new controls** | Ordinary short chat and discrete facts/math with no structured system prompt. Also keep the V1 controls and separate legacy prompts in any release gate. |

The training catalog and audit field notes use disjoint entities, layouts, natural wording, and specific arithmetic. The underlying actions are intentionally shared. An audit run tests structured command-following across that synthetic shift, not broad factuality, autonomous research, or mobile latency. Repeated scored use turns this audit into a regression set: reserve another blind check before promoting any model. If mixing replay, only V1 `split == "train"` is eligible and should be selected independently of either audit's outputs.

The new `source_lookup` label means an **attached synthetic in-memory record store only**. It is not HAL's web route and nothing in this patch invokes any tool. Examples deliberately contrast a correct result already in an attached packet (answer immediately), a precise unresolved request with the local store explicitly available (propose the lookup), and an available store with no identified subject (ask for clarification). Missing, conflicting or no-web live/future evidence is different: abstain. Dated evidence and corrections are matched to the requested subject and field, not merely the newest global update.

## Reproduce and score

File: `research/fixtures/grounding-tool-v2.jsonl`, UTF-8 and LF, CRC32 `a2855c0b`, SHA-256 `848027e728b1f4526db5577e38f669715bd4cdb469aeff072385c5f63f294bbd`. It uses the same native chat messages and compact `expected` JSON as V1. Never route split/group/scenario metadata or expected labels into the model prompt; no reasoning traces are part of the target.

```sh
python3 research/grounding_fixture_v2.py --check
python3 research/grounding_score_v2.py
python3 -m unittest discover -s tests -p 'test_grounding_fixture*.py'
python3 research/grounding_score_v2.py --baseline baseline-v2.jsonl --predictions candidate-v2.jsonl
python3 research/grounding_score_v2.py --v1 --baseline baseline-v1.jsonl --predictions candidate-v1.jsonl
```

Use raw per-ID decoded responses; malformed JSON, changed values, wrong or absent required source IDs, stale corrections, unjustified holds, and incorrect tool arguments fail the **strict** score. The independent spacing diagnostic allows leading/trailing whitespace and spacing between an identical number and identical known unit. It requires the exact same evidence IDs and does not change the exact score, permit fuzzy matches, round numbers, change letter case, or convert units. Report unsupported counts for both where relevant. On the preserved V1 post-training output, this diagnostic recognized two more exact-value corrections with presentation differences (5/13 strict grounded, 7/13 including spacing) and **did not** recover any direct source lookup.

Release guidance: compare identical decoding budgets, the fixed baseline and candidate, the fresh audits, previous synthetic regression suites and unrelated raw controls. A model that improves the structured lane but regresses ordinary chat should stay behind the explicit structured lane and out of default routing; more representation in training is not by itself evidence to reverse that.
