# AXIOM / G03 engineering log

![Runtime G03](https://img.shields.io/badge/runtime-G03-333333) ![AXIOM](https://img.shields.io/badge/AXIOM-0.2-333333) ![Weights](https://img.shields.io/badge/weights-unchanged-lightgrey)

## Architecture
```mermaid
flowchart TD
 S[SYNCHRONY principles] --> P[AXIOM model guidance]
 P --> D[Deliberation and answer review]
 D --> R[Response]
 D --> T[Tool proposal]
 T --> G{Runtime capability decision}
 G -->|Authorized| X[Existing tool harness]
 G -->|Denied| B[No execution]
 A[AEGIS release gate] --> W[Candidate weights]
 W -. future validated promotion .-> P
```

## Evidence ledger
| Component | State | Evidence |
|---|---|---|
| Chat guidance | Integrated | a8452bd |
| External research consent | Integrated | a0b1920 |
| Structured capability gate | Integrated | f538bc1 |
| Boolean decision truth table | 32/32 passed | Isolated JS execution, not browser E2E |
| Browser self-tests | Six added | Not yet executed in browser |
| Seed curriculum | 10 authored examples | axiom_seed.jsonl |
| SFT export | Implemented | axiom_prepare.py; Python execution pending |
| Neural training | Pending | No new weights |
| Independent evaluation | Pending | No safety score |
| Deployment | Unverified | See Actions |

## Research pipeline
```mermaid
flowchart LR
 A[10 seed examples] --> B[Validate and export]
 B -. expand and review .-> C[2000 target training cases]
 C -. controlled training .-> D[Four variants]
 E[500 target independent cases] -. blind evaluation .-> D
 D -. AEGIS review .-> F[Candidate release]
```

## Reproduce
```sh
python research/axiom_prepare.py
python research/axiom_prepare.py --structured --output /tmp/axiom-sft.jsonl
```
The seed is illustrative, not sufficient for training or held-out evaluation. The structured runtime decision concerns capability authorization only, not general ethical reasoning. Privacy detection remains heuristic; research intent is inferred from existing routing or explicit source mode. No claim of comprehensive safety, deployment success or model improvement.
