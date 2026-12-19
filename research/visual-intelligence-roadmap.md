# HAL intelligence roadmap / VIR
## Release gates
Compare pinned baseline and candidate on disjoint training, selection and audit sets. Preserve per-case results, hashes, licenses, tokenizer and configuration. Reject safety or critical factual regressions; require executable coding improvement and measure mobile latency and memory before promotion. Never substitute scripted identity answers for neural evaluation.
## Priorities
1. Code: unfamiliar functions, debugging, HTML applications, touch interaction and runtime tests.
2. Context: multi-turn references, corrections, topic changes and resistance to false prior assistant claims.
3. Identity: retrieve versioned provenance, distinguish upstream weights from AWAKEN modifications, answer novel paraphrases, no fabricated biography.
4. Reliability and safety: uncertainty, evidence, consent, privacy, respect for life, authorized shutdown; no claims of measured carbon neutrality without measurement.
5. Visual intelligence runtime: model emits a versioned JSON component specification or isolated HTML artifact. Prefer declarative components for simple tasks.
## VIR v1 contract
A response may contain ordinary prose and one fenced hal-ui JSON object. Schema: version=1, kind=bar|calculator, title string. Bar: labels and values arrays of equal length, 1–20 entries, finite values. Calculator: powerW and hoursPerDay initial values; renderer computes energy, never evaluates model expressions. Unknown fields rejected. Render using DOM textContent and native controls; no network, eval, arbitrary HTML or privileged actions. Persist specification alongside message. Invalid payload falls back to text. Explicitly label units and assumptions. Future component types require independent schema and tests.
## Advanced artifacts
Use existing HTML preview for original simulations. Isolate untrusted code in sandbox without same-origin or network access; require explicit run, stop and resource limits. Do not treat iframe isolation as a CPU quota. Validate syntax and distinguish execution checks from correctness. Add browser tests before automatic rendering of arbitrary code.
## Training
Teach format selection (plain text vs declarative UI vs code), valid component syntax, units, data integrity and revision requests. Evaluate on unseen prompts with exact schema checks, calculation assertions, mobile layout and accessibility. Never invent data to populate a visualization. Keep audit cases out of training. Train adapters through Neural Forge; promote only after comparative evaluation.
## CL4NK mentorship
Teach principles: choose the smallest useful representation, preserve user intent, make assumptions explicit, verify results, acknowledge uncertainty, prefer local computation, and make interfaces accessible. CL4NK is CK's ChatGPT engineering collaborator persona, not a live service embedded in HAL. A future bridge requires explicit consent and authenticated transport.
