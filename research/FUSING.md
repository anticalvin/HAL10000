# AWAKEN Research / FUSING

Status: the browser includes an observable warm single-model path and an opt-in multi-pass mode. Heterogeneous coordination remains an experiment; neither route has demonstrated a general accuracy advantage.

### Current browser behavior

- HAL Core remains the default. In Light effort, HAL Core and HAL FUSING both keep the existing 135M worker ready for the next chat turn. A normal text turn costs one model call. Exact arithmetic routed to the calculator still needs no model call.
- HAL allows one short, same-worker repair only for a concrete failure: no usable output, requested JSON that does not parse, disagreement with a parsed local calculation, or missing/out-of-range citation numbers on an explicit source request. The retry has no new tool permissions and uses the same turn deadline.
- This checks formatting and source-number references, not factual truth. A failed source pass does not license invented evidence; any retrieved excerpts stay available. An independently calculated result is safe to return even if generation fails.
- Medium/Deliberate remains opt-in. Desktop FUSING can still hand a proposal from 135M to the existing 360M model; mobile keeps its isolated 135M passes. This is not a claim that taking more passes improves every answer.
- Test: `node --test tests/fusing-policy.test.mjs`; `PLAYWRIGHT_MODULE=/path/to/playwright CHROME=/path/to/chromium node tests/fusing-browser.cjs`. The browser contract uses real UI and workers with deterministic model responses. Optional `HAL_REAL=1` samples two public 135M calls and requires the public model/runtime downloads; report that timing separately from mocked pass counts.

Hypothesis: heterogeneous small local models can improve task accuracy over a single model under matched latency, memory and token budgets. Negative results are valid.

## Architecture
```mermaid
flowchart TD
 U[User and scoped context] --> R[Coordinator]
 R --> A[Interpreter]
 R --> B[Solver]
 A --> W[Structured workspace]
 B --> W
 W --> C[Independent critic]
 C --> S[Evidence-aware synthesis]
 S --> H[One HAL response]
```

FUSING I: independent candidate generation and critique. II: structured shared workspace, bounded revision. III: token-level cooperation with tokenizer alignment or learned bridges, research only. IV: distillation of verified cooperative outputs into a single student checkpoint. Do not average incompatible architectures.

## Candidates
SmolLM2-135M, Gemma-3-270M, Qwen3.5-0.8B, MobileLLM-Pro-1B, MobileLLM-R2-2.5B. Roles are hypotheses, not demonstrated capabilities. Verify licenses, pinned revisions, quantized artifacts and runtime compatibility before deployment. Meta reference: https://huggingface.co/facebook/MobileLLM-R2-2.5B ; https://arxiv.org/abs/2511.06719 . Related research: https://arxiv.org/abs/2406.04692 (Mixture-of-Agents), https://arxiv.org/abs/2305.14325 (multiagent debate).

## Mobile execution
Keep HAL Core default. Experimental FUSING selector only after tests. Begin with two small existing ONNX models, sequential worker execution, dispose model and terminate worker before switching, cache artifacts where supported. Measure reload cost, memory, energy, and cancellation. STREAM partitioning is a separate prerequisite for larger models; disk caching is not layer streaming. Rust/WASM can schedule but cannot remove memory limits. No native Magnitude integration assumed.

## Workspace contract
Each agent returns task interpretation, candidate answer, evidence IDs, unresolved questions, and checks. Treat outputs as untrusted data; no independent tool permissions. Coordinator owns consent, privacy, tool budgets, and cancellation. Never treat agreement as factual verification. Use deterministic checks and trusted evidence where available. Cap at one critique and one synthesis pass initially; fall back to single model on resource failure.

## Evaluation
Use held-out prompts covering conversation, corrections, factual grounding, current events, code execution, arithmetic, safety, and prompt injection. Compare each model alone, strongest single model with equal token budget, same-model self-review, heterogeneous fusion, and larger single model when feasible. Report accuracy, task success, unsupported claims, latency p50/p95, peak memory, downloads, crashes and energy proxy. Separate cold and warm runs. Initial proposed gate: +5 percentage points accuracy against strongest feasible matched baseline, no safety regression, zero crashes in 100 device trials, median latency no more than 2x baseline. Report uncertainty and failures; adjust gates before testing, not after seeing results.

## Milestones
1. Offline harness and fixtures; 2. two-model sequential prototype; 3. mobile resource profiling; 4. adaptive routing; 5. verified training corpus and student distillation; 6. optional token-level research. No new weights until training and held-out evaluation are completed.
