# HAL / Cognitive architecture · 174

AWAKEN R&D | Implementation ledger

```mermaid
flowchart TD
 U[User input] --> E[Executive routing]
 E --> A[ATLAS retrieval]
 E --> K[Kernel computation]
 E --> N[Neural engine]
 A --> N
 K --> V[Verification]
 N --> V
 V --> P[PRISM presentation]
 P --> U
 E -. observed events .-> T[Activity]
 V -. observed checks .-> T
 X[AXIOM privacy policy] -. gates .-> E
 L[EVOLUTION training and evaluation] -. future revisions .-> N
```

## Release 174
| System | Change | Evidence |
|---|---|---|
| PRISM | Safe DOM text rendering for headings, bold and bullets; original prose retained for persistence | Syntax checked; browser test pending |
| ATLAS | Query-term ranking, title weighting, URL deduplication, four-result host cap | Syntax checked; browser test pending |
| Executive / AXIOM | Existing routing and privacy gates retained | Not revalidated |
| Activity | Existing collapsed event summaries retained | Not revalidated |
| EVOLUTION | No new weights | Pending |

The diagram is conceptual; arrows are not a claim that every subsystem is independently implemented. The rank fixture could not be validated in the connector execution environment. No measured intelligence improvement is claimed.

## Release gates
- Compare frozen baseline against harness-only, weights-only and combined revisions on held-out tasks.
- Record exact model revision, quantization, device, cold/warm latency, completion, factual support, executable coding and crash rate.
- Test rendering of literal HTML, Markdown, saved chats and citations; test retrieval with duplicates, irrelevant sources and single-host dominance.
- Keep mobile memory bounded; no simultaneous model residency without device measurements.
- Never publish invented activity, benchmark numbers or silent engine substitutions.

## Next experiments
```mermaid
flowchart LR
 B[Frozen baseline] --> H[Harness only]
 B --> W[Weights only]
 H --> C[Combined]
 W --> C
 B --> M[Held-out evaluation]
 H --> M
 W --> M
 C --> M
 M --> G{Release gates}
 G -->|Pass| R[Release]
 G -->|Fail| F[Investigate]
```

Targets: 99% conversation and completion, 95% instruction following and grounded facts, 90% executable simple coding. These are goals, not results.
