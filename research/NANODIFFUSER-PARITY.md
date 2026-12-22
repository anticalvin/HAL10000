# NanoDiffuser: improve the same model and prove it

This note covers HAL’s exact browser pin, [utkucoban/NanoDiffuser at 1ddd730](https://huggingface.co/utkucoban/NanoDiffuser/commit/1ddd730293a25d47a4393a372c21c18f00c16dfa), not the distinct iOS or full-precision exports. There is no recommended new checkpoint, data upload, provider account, or production runtime change.

## What the contract confirms

[The exporter’s manifest](https://huggingface.co/utkucoban/NanoDiffuser/blob/main/manifest.json) and [primary model card](https://huggingface.co/utkucoban/NanoDiffuser#how-generation-works) agree with HAL on the model filenames, 77 CLIP positions including special tokens, INT32 input, one U-Net invocation and a native 512 × 512 decoder. The export uses timestep 999, unit initial-noise/input scales, and the exported DEIS update **14.642590522766113 × initial latent − 14.579278945922852 × predicted noise**. CFG is off. [The training authors’ usage](https://huggingface.co/IDKiro/sdxs-512-dreamshaper#diffusers-usage) also prescribes one step and zero guidance. The [scheduler config](https://huggingface.co/utkucoban/NanoDiffuser/blob/main/scheduler/scheduler_config.json) uses epsilon prediction and trailing timesteps, but its solver-order setting is not the number of passes this distilled model should run. Adding extra U-Net steps to the same two scalar coefficients is not a valid improvement.

The pinned decoder already returns channel-first RGB in [0, 1]. HAL’s bounded [0, 1] conversion is appropriate: **do not apply a second [-1,1] normalization, extra latent scaling, or a gamma transform to pretend sharpening**. [The TAESD author](https://github.com/madebyollin/taesd#taesd) documents conventions that differ from the large SD VAE. A different decoder could change detail, but it would not be this exact pinned three-graph pipeline. The eight files HAL loads total **400,453,031 bytes (381.9 MiB)**, excluding JS/WASM; this is a download budget, not peak VRAM.

Other deltas to measure rather than assume:

- HAL currently uses Transformers.js 3.5.2 in this route, while the NanoDiffuser author lists 4.2.0. Check exact token IDs from the **same** tokenizer and short/long prompts before treating this library difference as a quality issue. The primary [tokenizer configuration](https://huggingface.co/utkucoban/NanoDiffuser/blob/main/tokenizer/tokenizer_config.json) specifies CLIP, an explicit end token also used for padding, and model length 77. Counting positions is not token parity.
- HAL’s float32-to-FP16 helper truncates rather than round-to-nearest-even. On exactly HAL’s 16,384 seed-42 Gaussian inputs, 8,228 encoded values differed from NumPy’s IEEE nearest-even conversion. Mean error was 0.0002822 vs 0.0001417, and the legacy rounding difference multiplied by the DEIS sample coefficient had RMS 0.00607. This is a **tensor-only** diagnosis, not proof of visible detail. Test one rounding change at a time on the exact outputs; do not change the noise seed sequence at the same time.
- NanoDiffuser's default browser backend is WebGPU, not a documented CPU implementation of these exact graphs. Its [iOS publisher](https://huggingface.co/utkucoban/NanoDiffuser-iOS) identifies the CPU-friendly FP32-compute export as a different set of files. [ONNX Runtime’s float16 notes](https://onnxruntime.ai/docs/performance/model-optimizations/float16.html) also caution about CPU float16 support. Our Chromium adapter lacks shader-f16. Two bounded requests for the exact decoder artifacts timed out, so no full weights were downloaded and no real neural sample was produced here.

## Highest-value realistic next test

1. On a shader-f16 device, keep the same weights, token length, 512 resolution, seed, scheduler, runtime and cache state. Turn off face restoration and neural upscale for the fidelity test. Save the native PNG; a screenshot, a procedural study and an enlarged PNG are not evidence of model quality.
2. Start with **composition**, **count**, and **occlusion** in `image_benchmark.json`, at the predeclared seeds 42, 137 and 2026. Compare the exact existing prompt against a shorter prompt with subject/count and placement first, then medium/light. Use all runs, not just the best image. Start with a single paired seed if testing budget is tight. Treat deferred texture/style tokens as optional, never the required count or placement.
3. Keep count, relative position, requested traits and visible detail as separate human scores. Sharper edges do not make an image more correct. Record cold first load separately from warm files; initialization may still recur. Report measured process peak RSS or GPU memory with the method, not an estimate from asset sizes.
4. If one-pass input improvements saturate, try a visibly labeled **Pick a variant** mode with three predeclared single-step seeds, rendered sequentially and selected by the user. This keeps the exact graphs and a single generation at a time, but increases total wait; it does not make an individual seed smarter. Only use restoration or enlargement as optional outputs; keep the native PNG for comparison. Launch it as an improvement only after counts/placement and visible quality win on the same held-out prompts.

No derivative artifact was verified or published. If a future change actually needs different decoder weights or a different precision export, call it that, measure it separately, and review the model’s OpenRAIL++ notices and use conditions before any redistribution. It is not an exact-pin win.

## Minimal reproducible evidence

Download the pinned manifest (679 bytes) from [the exact revision’s public resolver](https://huggingface.co/utkucoban/NanoDiffuser/resolve/1ddd730293a25d47a4393a372c21c18f00c16dfa/manifest.json), then:

```sh
python research/nanodiffuser_evidence.py contract index.html manifest.json
python -m pip install Pillow
python research/nanodiffuser_evidence.py pair /path/to/runs.json > /path/to/report.json
python -m unittest discover -s research -p 'test_nanodiffuser_evidence.py'
```

Example local `runs.json`. Put the real native PNGs alongside it and replace all illustrative measurements with observed values. Both prompts describe the same requested objects/placements; the changed axis is word order only.

```json
{
  "case": "composition",
  "seed": 42,
  "axis": "prompt",
  "baseline": {
    "png": "baseline.png",
    "revision": "1ddd730293a25d47a4393a372c21c18f00c16dfa",
    "seed": 42, "backend": "webgpu", "stage": "native_512", "steps": 1, "cfg": 0,
    "device": "record actual device and adapter",
    "runtime": "record identical HAL build, browser and ORT version",
    "cache_state": "warm", "postprocess": "same Light defaults",
    "input_text": "A red ceramic cup to the left of a blue glass bottle on a white table"
  },
  "candidate": {
    "png": "candidate.png",
    "revision": "1ddd730293a25d47a4393a372c21c18f00c16dfa",
    "seed": 42, "backend": "webgpu", "stage": "native_512", "steps": 1, "cfg": 0,
    "device": "record actual device and adapter",
    "runtime": "record identical HAL build, browser and ORT version",
    "cache_state": "warm", "postprocess": "same Light defaults",
    "input_text": "Left: red ceramic cup. Right: blue glass bottle. Both on a white table."
  }
}
```

Optional per run: `latency_ms`, `peak_memory_mib` with `memory_method`, and `tokens` (record what was counted). For a sampling repeat use `axis: "repeat"`; for finishing use `axis: "postprocess"` and retain identical model-input text. Optional top-level `review` has `baseline` and `candidate` records with `subject_count`, `relative_position`, and `requested_traits` rated `pass`, `fail`, `unclear` or `not_applicable`, plus `details` 0–3 and optional `notes`. Compare the images without reading which is the candidate first. A missing human review never becomes a quality result.

The tool checks real decoded dimensions, exact RGB identity, changed pixels, contrast, clipping and edge statistics, then preserves the recorded timing/memory and ratings. Metadata such as seed is operator-recorded, not independently attested by a PNG. Test fixtures need explicit `--fixture` and cannot be reported as neural generation.

## Training-weight comparisons

Keep this script's same-weights prompt/postprocess/repeat checks for runtime experiments. For a single changed training-weight arm, use the separate [blinded image holdout workflow](HAL-IMAGE-HOLDOUT.md). It reuses native PNG decoding, freezes 16 prompt/latent pairs before review, and marks synthetic output ineligible for model-quality evidence.
