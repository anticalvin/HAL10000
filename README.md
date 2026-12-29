<div align="center">

<img src="docs/hal-banner.svg" alt="AWAKEN HAL — local-first intelligence" width="900"/>

# HAL

**Intelligence through engineering, not scale alone.**

An experimental local-first multimodal AI system by AWAKEN.

[Launch HAL](https://anticalvin.github.io/HAL10000/) · [Research](research/) · [Development history](https://github.com/anticalvin/HAL10000/commits/main/)

![Build](https://img.shields.io/badge/Browser_build-150-9d3026?style=flat-square)
![Status](https://img.shields.io/badge/Status-Experimental-555555?style=flat-square)
![Runtime](https://img.shields.io/badge/Runtime-WebGPU%20%2F%20WASM-555555?style=flat-square)

</div>

## What is HAL?

HAL is an AWAKEN research project exploring practical AI that runs on everyday hardware, including an iPhone browser. It combines compact language models, visual understanding, image generation, research tools and code previews into one interface.

Our hypothesis is that better coordination, targeted training, verification and efficient execution can improve useful intelligence without relying exclusively on larger models. This is a research direction, not a claim of superiority over larger systems.

## What can HAL do today?

| Capability | What it means for you | Evidence / maturity |
| :--- | :--- | :--- |
| 💬 Conversation | Ask questions and receive locally generated text | Demonstrated; accuracy inconsistent |
| 🔎 Research | Retrieve external sources and compose cited answers | Demonstrated; factual synthesis still imperfect |
| 👁 Vision | Describe uploaded images | Demonstrated in user testing; not benchmarked |
| 🎨 Image generation | Generate images using NanoDiffuser | Demonstrated on iPhone; GPU failures remain possible |
| 💻 Coding | Generate code and inspect or preview HTML | Demonstrated; functional correctness unreliable |
| 🔊 Voice | Browser speech interface | Implemented; browser/provider dependent |
| 🧪 STREAM | Read a bounded sample of real model weights | Experimental transport diagnostic; not streamed inference |
| 🎮 DOOM research | Explore compact learned game policies | Training reported completed; live hosting blocked |

## In review: what you’ll notice first

These changes are in pull requests, not verified live on the public site.

- **[A model that stays ready](https://github.com/anticalvin/HAL10000/pull/1).** Send two normal messages. The second can use the same loaded 135M model. In the same Chromium replay, two messages went from **2 worker starts to 1**, at one pass per ordinary reply. If a check such as valid JSON fails, HAL can try one correction. Model output was mocked, so this doesn’t establish a speedup.
- **[Sources you can open without loading a model](https://github.com/anticalvin/HAL10000/pull/2).** Ask for South Africa’s three capitals with citations, then ask which is legislative. The staged chat used **1 mocked Wikipedia lookup and 0 model starts** across both turns. An explicit “without searching the web” overrode the Sources switch and made no source request. If the excerpt can’t verify the answer, HAL says so rather than attaching an unrelated link.
- **[Check the build people actually open](https://github.com/anticalvin/HAL10000/pull/3).** Pages must check the normal site URL against the exact build, not just whether a deploy job passed. The staged release passed **13 HTTP checks** including the source module, both WASM files, and the release marker. Public deployment still needs its own pass.

### Also in review

- **[Local tools with clear limits](https://github.com/anticalvin/HAL10000/pull/6).** Basic calculations and numerical-kernel requests can finish without opening a language model. A 390 px Chromium test ran both, handled an invalid input, and took another turn with networking blocked and no language worker.
- **[One useful correction for broken HTML](https://github.com/anticalvin/HAL10000/pull/7).** HAL reports a missing element to the model and asks for one repair. If both versions fail the check, it doesn’t attach a broken file. With mocked model replies, a repaired counter worked in Preview and the exact downloaded HTML worked in a fresh offline browser. This doesn’t establish general coding ability.
- **[More control over image direction and export](https://github.com/anticalvin/HAL10000/pull/8).** HAL preserves explicit placement and seed, and labels a 2× export as an upscale. Where diffusion can’t run, the explicit local drawing option made a real **1024 × 1024 PNG** in phone-sized Chromium. Repeating a seed gave identical files; changing it changed the output. This verifies procedural art, not sharper neural images.
- **[A gate for changing model weights](https://github.com/anticalvin/HAL10000/pull/5).** Two quantized variants ran against 16 held-out prompts each. Neither passed the strict answer contract, so neither qualified to replace the current model. This adds evaluation, not new default weights or proof of faster iPhone inference.
- **[An artifact test that follows the actual menu](https://github.com/anticalvin/HAL10000/pull/4).** The test now opens Menu → Settings → Make an HTML artifact, including after reload. This changes the test, not the app.

## HAL Nano · local coding research

Experimental phone/desktop chat engines: open the normal HAL model picker and choose **HAL Nano / CPU** or **HAL Nano / WebGPU** (supported browsers only). These use pinned upstream Qwen Coder 0.5B quantizations, the same HAL tools and conversation harness, and a deliberately small context. [Nano lab](nano.html) · [provenance, measured results, and weight experiment](docs/HAL-NANO.md). No HAL-trained checkpoint is selected yet.

## How HAL works

```mermaid
flowchart TD
 U[Human request] --> R[Intent routing]
 R --> L[HAL Core / language]
 R --> W[Research tools]
 R --> V[Vision]
 R --> D[Image diffusion]
 R --> C[Code generation]
 W --> L
 L --> A[Response]
 V --> A
 D --> I[Generated image]
 I --> V
 C --> P[Sandboxed preview]
 P --> A
```

The diagram represents the application-level architecture. These are cooperating components, not one merged neural network. Visual feedback is experimental and can fail on constrained devices.

## The AWAKEN research programmes

| Programme | Purpose | Current stage |
| --- | --- | --- |
| **CORE** | Compact language intelligence and tool coordination | Active application |
| **SYNTHESIS** | Connect language, image creation and visual feedback | Partial runtime integration; seed curriculum |
| **STREAM** | Reduce memory pressure through staged weight execution | Transport experiment |
| **CROSS-BRIDGE** | Learn from observed failures and evaluate generalization | Training research |
| **AXIOM / AEGIS** | Alignment, assurance and honest uncertainty | Application-level research |
| **SYNCHRONY** | Human agency and beneficial human–AI cooperation | Research doctrine |

```mermaid
flowchart LR
 F[Observed failure] --> E[Curated training example]
 E --> T[Candidate training]
 T --> B[Held-out evaluation]
 B --> G{Improvement verified?}
 G -->|Yes| P[Promote candidate]
 G -->|No| F
```

This is the intended Cross-Bridge learning cycle. A dataset or training run alone does not establish an improvement.

## STREAM: can larger models fit on smaller devices?

```mermaid
flowchart LR
 H[Model repository] --> S[Browser storage]
 S -. proposed .-> R[Rust / WASM scheduler]
 R -. proposed .-> G[Active WebGPU layers]
 G -. proposed .-> O[Inference output]
 H --> T[16 MiB transport probe]
```

HAL 150 includes an opt-in diagnostic that reads up to 16 MiB of NanoDiffuser weights and reports transfer time and delivered chunk sizes. It does not yet execute neural layers independently, measure peak GPU memory, or provide a new selectable model.

## Development milestones

| Browser build | Milestone |
| --- | --- |
| 142 | Improved image generation observed in user testing |
| 143–144 | Image reliability and code preview iteration |
| 146–147 | Coding and research failure cases identified |
| 148 | Research query normalization and evidence filtering |
| 149 | Visual feedback integration and SYNTHESIS seed dataset |
| 150 | Bounded model-weight streaming diagnostic |

## What comes next?

- [ ] Measure real-device latency, memory and reliability using reproducible tests.
- [ ] Train and evaluate candidate language weights against held-out requests.
- [ ] Verify generated code behavior, not just syntax.
- [ ] Improve image generation quality and visual self-correction.
- [ ] Prototype executable model partitions and a Rust/WASM scheduler.
- [ ] Offer an experimental STREAM model alongside stable Core once inference works.

## Privacy, safety and limitations

Local inference is not the same as fully offline operation: model downloads, external research and browser speech services may use the network. Do not enter sensitive information into public deployments. HAL can hallucinate, misinterpret sources, produce broken code or encounter GPU memory failures. No AGI, unified neural weights, or measured efficiency advantage is claimed.

## Research and developer notes

- [Where HAL’s models come from and what counts as a HAL-trained derivative](docs/HAL-MODEL-LINEAGE.md)
- [AXIOM progress](research/AXIOM_PROGRESS.md)
- [AXIOM protocol](research/AXIOM.md)
- [SYNCHRONY doctrine](research/SYNCHRONY.md)
- [SYNTHESIS G01 seed dataset](research/synthesis_g01.jsonl)

The repository also contains the earlier Rust-first persistent research runtime. Run `cargo run --release` and open `http://localhost:8080`. For its container deployment use writable persistent storage at `/data` (UID 10001), single replica only. Its read-only interface exposes state publicly; do not store private facts or secrets. The original background experiment is a fixed-rule sanity check, not learning. Earlier GENESIS modules were not yet migrated. CI should pass before deployment.

---

<div align="center">

**AWAKEN / HAL RESEARCH**

Build capability. Measure it. Improve it.

</div>
