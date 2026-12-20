# HAL10000
Rust-first persistent research runtime. Run cargo run --release and open http://localhost:8080. For deployment use a continuously running container with writable persistent storage mounted at /data (UID 10001). Single replica only. No secrets or private facts in public deployment. The current interface is read-only and exposes state publicly; do not store sensitive data. The background experiment is a fixed-rule sanity check, not learning. DOOM integration is planned: use ViZDoom with legally obtained assets and isolated game worker. Previous GENESIS modules are not yet migrated. No claim of AGI or measured efficiency. CI must pass before deployment.


## AXIOM / SYNCHRONY research

**G03 · AXIOM 0.2** — application-level alignment experiment; weights unchanged.

[Visual architecture and engineering progress](research/AXIOM_PROGRESS.md) · [Experiment protocol](research/AXIOM.md) · [SYNCHRONY doctrine](research/SYNCHRONY.md)

```mermaid
flowchart LR
 S[SYNCHRONY] --> A[AXIOM reasoning]
 S --> G[AEGIS assurance]
 A --> H[HAL]
 G --> H
 H --> E[Independent evaluation]
```
