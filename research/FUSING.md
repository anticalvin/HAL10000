# AWAKEN Research / FUSING

Status: proposal, no experimental results or deployed runtime.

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
