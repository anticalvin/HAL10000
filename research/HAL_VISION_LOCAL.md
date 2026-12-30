# HAL Vision | Local LCM experiment

Status: experimental Python reference implementation. No measured results yet. Existing browser generator unchanged.

## Architecture

```mermaid
flowchart LR
 P[Prompt and seed] --> T[Local text encoder]
 T --> D[SD 1.5 + LCM LoRA]
 D --> V[Local VAE]
 V --> I[PNG]
 D --> M[Latency metrics]
```

No hosted inference. Initial model downloads require internet. Review upstream licenses and pin revisions before distribution.

## Run

In a fresh Python environment install compatible versions of torch, diffusers, transformers, accelerate, peft and safetensors.

```sh
python research/vision_local_lcm.py "A red bicycle beside a blue door" --steps 4 --runs 3
python research/vision_local_lcm.py "A red bicycle beside a blue door" --steps 2 --offline --output vision-fast
```

## Evaluation

Compare against existing SDXS at 512 pixels, using identical prompts and seeds. Record cold load, first inference, median warm latency, peak memory where available, failure rate and blinded human quality ratings. Compare 2, 4 and 8 steps. Do not infer phone performance from desktop measurements.

Initial prompts:
- A red bicycle beside a blue door
- Three yellow lemons on a dark ceramic plate
- A minimalist white desk lamp on a walnut table
- A small astronaut standing in a greenhouse
- A watercolor of a rainy coastal village
- A poster with the exact word HAL
- A green cube left of a red sphere
- A portrait lit by a single soft window

Target: expand to 150 cases covering realism, composition, typography, spatial relations and creative interpretation. Editing and character consistency require separate capabilities and are not implemented.

## Mobile integration gate

The Python runner is a reference, not a mobile browser runtime. Export the fused model and validate ONNX graph compatibility, scheduler parity, WebGPU operators, numerical precision, asset size and peak memory. Test on actual phones before enabling in chat. Keep SDXS intact. Do not remove device safeguards without evidence.

Targets (not results): 512x512, warm latency under 10 seconds, zero remote inference, offline after installation. Quantization and 768-pixel generation are experiments, not proven mobile presets.
