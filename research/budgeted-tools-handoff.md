# HAL engineer handoff: get more right at the same compute budget

**Keep HAL Core small.** Optimize the route, evidence, and decoding before
changing the model. The model should write from tool results, not decide what
a source says or whether an action is allowed. The profiles adjacent to this
note are an optional, metadata-only research inventory. They do not add a
picker, load a model or change the application's configuration.

## One real same-weights experiment

On the same pinned `SmolLM2-135M-Instruct` q4 graph, Transformers.js 3.5.2 / Node
CPU, two threads, greedy decoding, cap 32 new tokens: the same 16 held-out cases
were run with and without one short instruction about citations, current
corrections, exact format, and stating unknowns. The two versions were
alternated in order per case in the same warm process.

| Raw reply measurement | Original | +34 input tokens per prompt |
|---|---:|---:|
| Strict behavior passes | 0/16 | 0/16 |
| Expected target mentioned (separate diagnostic) | 6/11 | 7/11 |
| Total new tokens | 346 | 237 |
| Warm median / p95 request, ms | 540.46 / 865.24 | 430.47 / 775.55 |

Mentioning a correct target is not enough to establish a correct answer.
Less generation made this small batch shorter, not more useful by the strict
contract. This is a local CPU prompt-only trial, not the HAL browser flow,
a trained checkpoint comparison, a broad win, or a phone benchmark.
The [quality harness](https://github.com/anticalvin/HAL10000/pull/5) separates
real model output from routing telemetry. The same test found the alternative
q8 graph shorter on disk but also **0/16** strictly; do not promote either result.

## First PR to get more answers right: a bounded tool contract

1. Start with the existing `executionPlan`, worker, Sources, recent turns, and
   current workbench tools. Let a single typed planner produce
   `{route, allowedTools, network, evidenceReadLimit, maxNewTokens}`.
   Deterministic local modes (exact arithmetic, current chat facts, clear
   editor commands) should not load or query the model. Honor user network
   choices before model routing. Keep time, I/O and turn/pass budgets explicit.
2. Tool messages are typed data, for example
   `{tool, status, value, sourceIds, turnIds, briefExcerpt}`. For source-backed
   questions, retrieve a small, relevant set of excerpts; attach citations
   outside model-generated prose from the retrieved IDs. If no excerpt
   supports the requested fact, report that it was not verified. A valid ID
   does not prove entailment; check a narrow factual claim or show the
   actual excerpt. In chat memory, use the most recent applicable correction
   and keep the original turn reference; do not treat a model summary as fact.
3. If the model selects an allowed tool or generates an editable draft, parse
   that candidate against a short schema, validate IDs/arguments and user
   intent, then let host code decide if it may run. No model-generated tool
   names, arbitrary command execution or automatic publication. Keep tools
   read-only by default. Allow a single budgeted repair for a malformed
   structured reply or fall back to a clear explanation. A grammar can make
   output parseable; it cannot make it true. [llama.cpp's grammar guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md)
   documents structured decoding and its JSON Schema limitations.
4. Compare four branches on one fixture: current 135M, same 135M with tools
   and typed evidence, that same assisted branch with a validated-action
   adapter if useful, then optional Qwen with the **identical** tools and output
   budget. Keep routing, grounded correctness, citation accuracy, physical
   browser performance and file bytes separate. Include a two-chat correction,
   missing source, contradictory source, explicitly offline request and one
   editable local artifact. Require no invented citations or unauthorized
   route in the release fixture, honest missing-evidence behavior, and no
   regression for working app actions. Log input/output tokens, actual tool
   calls, generated passes, time to first useful result, and memory separately.

## Train actions, not prose or hidden reasoning

Build a small, consented or synthetic trace dataset whose success is
replayable: canonical messages, permitted action schema, selected action and
arguments (or explicit no-tool/abstain), provenance IDs, and verifier result.
Keep negative examples: forbidden or unnecessary lookup, stale user fact,
missing source, malformed arguments, and draft-only execution. A teacher can
propose a record, but only a deterministic action replay and independent
answer check can accept it. No exports of private project or chat contents.

Maintain one semantic schema but serialize using each model's native chat
template and tokenize separately. Supervise the accepted action and final
structured answer, not the prompt or any hidden chain of thought. Train and
version adapters **per base architecture and revision**; do not copy adapter
tensors between SmolLM and Qwen. Save rank, precision, data versions,
normalization, base revision and evaluation seed. Make a small first pass only
if the unchanged model plus tooling still makes recoverable selection or
argument errors. Split by task family, source, and paraphrase group rather
than quoting near copies across training and audit. Leave the final split
untouched; include normal conversations as no-regression tests before safely
publishing a candidate. Preserve the current default and rollback manifest.
See [Hugging Face's chat templating guide](https://huggingface.co/docs/transformers/chat_templating)
and [PEFT's quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization).

## Optional model research, not an app change

- **HAL Vector is already Qwen.** In `index.html` at `0cb498d`, it selects the
  community Qwen2.5-Coder 0.5B ONNX, disables it on the narrow/mobile policy,
  and sets q4 in the worker. The measured file-list size of that pinned
  [community Q4 graph](https://huggingface.co/onnx-community/Qwen2.5-Coder-0.5B-Instruct/tree/604bb1988ff789d5024d589c63cf9ae81c0c8ab5/onnx)
  is 862,087,110 B, not a small background fetch. The Apache-2.0
  [official Qwen model](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25)
  also has a native
  [official GGUF q4_0 export](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/tree/ebb2015119c907b064c512bf053e945850b5875f)
  of 428,730,240 B.
  Native GGUF and browser ONNX are different runners.
- **Only test a Qwen comparison with separate explicit opt-in.** The
  [Qwen3 0.6B optimized ONNX conversion](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX-OPT/tree/4799e655597b49210adb5c1ebe5b9d3bd04005a0)
  pins the q4f16 graph plus its sidecar (355,513,265 B), nearly twice the
  pinned 135M q4 graph. The converter documents WebGPU; check
  `shader-f16`, worker boot, cancel, warm/uncached loading, and stable
  cache recovery before drawing any conclusions about browser use.
  Do not silently retry a different backend with another large download.
  Disable thinking, and keep [Qwen's Hermes template](https://qwen.readthedocs.io/en/latest/framework/function_call.html)
  inside a small adapter rather than baking it into the app's tool protocol.
  A local craft/code edit is a reasonable optional trial; not default chat.
- **Qwen3.5 0.8B is not a replacement path.** Its
  [official template](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/chat_template.jinja)
  formats tool calls differently and its basic mode does not need thinking.
  The pinned ggml-org q4_0 text profile is 563,036,064 B; no browser proof.
  Keep a native experiment separate from HAL's existing Worker and ONNX stack.

Inspect byte totals and declared prerequisites without downloading:

```sh
node --test tests/profile-preflight.test.mjs
node research/profile-preflight.mjs
node research/profile-preflight.mjs --profile qwen3-optimized-browser-trial \
  --backend browser-webgpu --feature shader-f16 --graph-budget 400000000 --opt-in
```

This dry run only inspects arguments plus a local manifest. It does not query
your adapter, start model inference, hit the network or confirm that a
profile will fit in memory. Graph bytes exclude tokenizer, runtime, cache,
KV state and GPU allocations. Treat it as a pre-experiment checklist, not a
compatibility verdict.
