# HAL10000 OVERDRIVE
Status: research plan, not deployed capabilities.
Goal: maximize verified task success per joule and peak memory on mobile.

## Candidate registry
Training: PyTorch, PEFT, TRL, torchtune, Accelerate, Diffusers, TorchAO, Optimum, Safetensors.
Runtime: Transformers.js, ONNX Runtime, WebLLM, llama.cpp, Candle, Burn.
Image: NanoDiffuser baseline, SD-Turbo, SDXL-Lightning, FLUX.1-schnell, ControlNet, IP-Adapter, CodeFormer, GFPGAN, Real-ESRGAN, Swin2SR.
Vision: Florence-2, OpenCLIP, MediaPipe, Grounding DINO, SAM, Depth Anything V2, OpenCV.
Tools: SearXNG, Readability, Tesseract, PDF.js, SQLite WASM, sqlite-vec, Tantivy, n0ise, Whisper.cpp, Kokoro, Tree-sitter, QuickJS, Pyodide, SymPy, Rapier, Three.js, Playwright.
Evaluation: lm-evaluation-harness, GenEval, T2I-CompBench, independent HAL tests.

## Execution order
1. Verify existing mobile runtime, keyboard, image restoration and model disposal. Record cold/warm latency, peak memory where measurable, failures.
2. Retrieve Dialogue G03 and Code Forge results. Reject regressions. Expand independent audits; never train on audit prompts.
3. Identify exact trainable diffusion checkpoint and license; compare precision variants with fixed seeds. Train LoRA on licensed diverse captioned data only after compute is provisioned. Preserve scheduler compatibility.
4. Evaluate subject alignment, count, spatial relationships, anatomy and human preference. Compare original and restored images. No claim of perfect anatomy from landmarks.
5. Export eligible weights, validate numerical parity and re-run audits on quantized browser model.
6. Build bounded controller with capability registry, resource leases, cancellation and explicit verification outcomes.
7. Add reference conditioning, research, audio and simulation only after compatibility and resource tests.

## Promotion contract
Record source revision, license, data provenance and split hashes, training config, seed, before/after weight hashes, baseline and candidate per-case results, quantized audit, mobile latency and failures. No automatic deployment. No paid compute without approval. No claims of improved weights without measured training and independent results. Energy measurements require device instrumentation; latency is not energy.

## Proposed 1000-point benchmark
Language 200; image 250; vision 150; code 150; tool routing 100; efficiency 100; memory 50. Scores require defined independent cases and measurements. Unmeasured categories are not awarded points. Hard gates: no critical regression, no fabricated verification, no crash in acceptance suite. Score is not a measure of universal intelligence.
