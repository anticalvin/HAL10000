# HAL Core: a same-135M coding weight experiment

This is a reproducible **weight update and behavioral comparison**, not a second coding wrapper or a production release. The base stays pinned and frozen; the candidate is a separately loadable adapter started from that exact base, not from the grounding V1/V2 adapters. There are no model blobs or external jobs in this change.

## Why this attempt differs

- [Experience training](../training/experience/train.py) already gates replay on tests, supervises completions, and compares paired scores. Its core exercise is a single generated Python list-task distribution and requires a Docker executor.
- [Code Forge](code_forge.py) already has a varied JS curriculum, separate selection/audit prompts, and LoRA. [Weight Registry](WEIGHT_REGISTRY.md) records that earlier Smol/Qwen coding candidates failed promotion. A new tiny fixture is not proof those broader problems are solved.
- [FUSING](FUSING.md) requires measured, matched comparisons and distinguishes agreement from verification. This experiment takes the verified-output distillation idea literally: show a bounded desired action, then test what it does. Avoid a second model call and do not train free-form reasoning traces.
- HAL's recent grounding V1 made the protocol much more reliable but did not solve direct source lookup and changed ordinary completions. This run uses plain-language grounded/factual and unrelated training replay and keeps separate ordinary checks. Neither prior audit feeds training. Any existing host execution, consent, source and runtime protections remain untouched.

## Frozen data and checks

`fixtures/coding-core-v1.jsonl` contains 101 training, 32 audit and 16 ordinary/factual control rows. CRC32 `d6c23f09`, SHA-256 `47b73bc4e8c1ee6059f853bff4a50da38c6ba1b099db98d861f8617e9b3767fd`. All examples are authored synthetic project fragments; no private prompts, copied corpora, secrets, genuine repositories' content, or hidden reasoning. Outputs contain the small edit, the missing requirement, or a concrete failing case, not purported tool logs or claims about what ran.

The training lane exercises named HTML button actions and decorative images, flex rows/grid declarations, one-return JS/Python utilities, bounded requirements questions, and write-before-fix boundary cases. The new audit mixes some seen mechanisms on new entities with specifically held-out HTML label/status, responsive flex stacks/wrap, ceilings, and signed composed arithmetic. The audit's distinct names, prompts, values, and family variants cannot stand in for multi-file repository edits. Hard cases include negative and zero inputs, exact boundary and off-by-one behaviors, wrong presence of Boolean versus integer, use of the wrong HTML field ID, and proving a test fails the current implementation before passing the fixed one.

Scores separate exact reference target, valid action envelope, verified behavior, and behavior present without the envelope. An alternative correct function earns behavior credit but not exact target credit. HTML is parsed with expected tag/attributes/text. CSS first passes the bounded declaration contract, then has a separate real Chromium layout probe at 320 and 840 CSS pixels. The test agent can independently inspect widths, gaps, alignment, and wrapping rather than trusting generated CSS. JS/Python checks interpret a small statically allowlisted arithmetic AST against case outputs without calling `eval`, launching a generated program, adding capabilities or enabling a network. This is not a general sandbox or claim of general code support.

## Offline reproducer

Use the [pinned Apache-2.0 SmolLM2 model revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) already downloaded as native safetensors, not a mutable online tag or the browser ONNX graph. The local weight SHA is checked in the trainer. Use local CPU PyTorch 2.7.1, Transformers 4.52.4, PEFT 0.15.2. The trainer will not fetch weights or use credentials.

```sh
python3 research/coding_core_fixture.py --check
python3 -m unittest discover -s tests -p test_coding_core.py
python3 training/experience/train_coding_core.py --fixture-only
python3 research/coding_core_score.py --emit-css /tmp/hal-coding-golden-css.json
PLAYWRIGHT_MODULE=/path/to/playwright CHROME=/path/to/chromium \
  node tests/coding-core-css.cjs /tmp/hal-coding-golden-css.json

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 training/experience/train_coding_core.py \
  --base /path/to/pinned-local-model --out /path/to/new-local-run --threads 2
python3 research/coding_core_score.py \
  --baseline /path/to/new-local-run/predictions-baseline.jsonl \
  --predictions /path/to/new-local-run/predictions-candidate.jsonl
```

The experiment uses 64 optimizer updates over two one-example microbatches per step, rank 8 on the attention and MLP projections, CPU activation checkpointing, and vocabulary logits for the completion only. The trainer proves the first adapter tensor change and matches all frozen tensor checksums before/after, saves a portable adapter, reloads it on an independent base, and uses the disabled/enabled adapter with the same held-out prompt and greedy 84-token budget. It records model/data hashes, device, raw outputs, behavior details, fit time and CPU response timing. Only inspect the audit after the planned run, not to tune individual answers. Keep runtime and CI release configuration unchanged.

## What to test next, not what to ship now

- Rank 8 across these modules has about 2.44M trainable parameters, under 2% of the 135M base. Compare rank 4 on the same modules (~1.22M), then Q/V-only or layer-limited rank at a fixed schedule and compute budget. Freezing most parameters reduces optimizer state, not the cost of traversing the base during training. An arbitrary sparse mask adds complexity and does not automatically save memory unless optimizer/storage and kernels exploit it.
- Full-update AdamW at FP32 needs roughly 2.15 GB for 134.5M weights, gradients, and two moments alone before activation/workspace overhead; the current CPU is already memory constrained. [LoRA's paper](https://arxiv.org/abs/2106.09685) justifies parameter-efficient frozen-base adaptation. [QLoRA](https://arxiv.org/abs/2305.14314) is a separate quantized training comparison if the backend is proven; its GPU figures do not establish this CPU or mobile behavior.
- The narrow research bar is more independently verified code across held-out work, no ordinary-control regression, and a credible review of unsupported operations and claimed tests. Report exact denominators and failures. A favorable score must then survive a fresh real-source/real-task set and true application UI/export behavior; it does not alone qualify the adapter as the default or prove a quantized browser build is equivalent.
