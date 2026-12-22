# HAL image preview: SDXS DreamShaper

**Status: optional experimental browser route.** HAL's lighter NanoDiffuser and local abstract studies remain available. SDXS's public exporter reports WebGPU inference on Apple silicon. HAL's current verification is a local, no-weight application/Worker fixture, not a repeat of its upstream benchmark, a visual quality win, or an actual image-training run. No image weights or generated sample artwork were included in this change.

## Try it on a compatible desktop

1. Open **Menu → Images → Image models** and choose **SDXS DreamShaper · desktop preview**. Selecting it does not download anything, and a reload starts with NanoDiffuser again.
2. Return to chat and submit an image request, for example: “Generate an image of a brass camera on the left and a blue glass bottle on the right, no lettering seed 42.”
3. The image card records the seed and shows the size and terms. **Run SDXS · 882 MB model pack** explicitly authorizes that device's first download (the browser inference runtime is extra). Use **Cancel SDXS** to stop and recover the original prompt and seed. If the browser rejects the pack, **Use NanoDiffuser instead** preserves that seed, and **Make a local abstract study** is a separate, plainly procedural alternative.
4. Save the native 512 × 512 PNG. The model/size/seed receipt survives reloading this conversation. From an existing NanoDiffuser image, open **Image options → Try SDXS with the same prompt and seed** for a comparison.

This is on-device inference: requests to the model/CDN hosts fetch static files, not prompts or reference pixels. It is not a remote generator. Desktop WebGPU with `shader-f16` is required. HAL blocks this experiment on phones and when the browser discloses under 8 GB of device memory; RAM is not VRAM. Capable devices can still run out of memory. Release the language runtime before generation, load only one image graph at a time, check each resource's pinned byte size, and preserve reusable assets in the browser's site cache where storage permits. **Remove cached SDXS model** in Engine settings keeps generated images but requires another download to run SDXS again. There is no automatic cloud inference, model downgrade, enlargement or extra denoising.

## What is actually pinned

| Component | Contract |
| --- | --- |
| Browser export | [skillsafeai SDXS ONNX receipt](https://huggingface.co/skillsafeai/sdxs-512-dreamshaper-onnx-webgpu/blob/b23bf8f4f809a0beb6d095bf52b5854e0b66caef/README.md), revision `b23bf8f4f809a0beb6d095bf52b5854e0b66caef` |
| Trainable original | [IDKiro SDXS-512-DreamShaper](https://huggingface.co/IDKiro/sdxs-512-dreamshaper/blob/76f720262bb051da75666b22c902a78c8e16c763/README.md), revision `76f720262bb051da75666b22c902a78c8e16c763`; distilled from DreamShaper 8 |
| Sizes from the pinned file tree | 246,275,486-byte CLIP, 631,766,742-byte U-Net, 2,467,568-byte TAESD; 1,584,581-byte vocabulary/merges. **882,094,377 bytes total** (841.2 MiB), excluding browser runtime assets and cache overhead. |
| Runtime | ORT WebGPU 1.29.0 and Transformers.js 3.5.2; 77-token CLIP, native 512 square, three sequential single-file graphs |
| Python/ONNX parity | [Author Euler scheduler](https://huggingface.co/IDKiro/sdxs-512-dreamshaper/blob/76f720262bb051da75666b22c902a78c8e16c763/scheduler/scheduler_config.json), one trailing Euler step, timestep 999, epsilon prediction, CFG off. The exporter documents signed decoder output, so HAL maps it to RGB once. This is not NanoDiffuser's DEIS recipe. |
| Use terms | [CreativeML Open RAIL++-M](https://github.com/Stability-AI/generative-models/blob/main/model_licenses/LICENSE-SDXL1.0) for this export, plus its recorded DreamShaper/Open RAIL-M lineage and MIT [TAESD](https://github.com/madebyollin/taesd). Observe the use restrictions and retain source notices in redistributed derivatives. |

The alternative was chosen for its known trainable lineage and smaller documented browser pack, **not** because it is proven sharper. The separately evaluated [gizza SD-Turbo WebGPU](https://huggingface.co/gizza-ai/sd-turbo-web) no-`shader-f16` build is about 1.65 GiB before cache overhead and under Stability Community terms; Microsoft's separate WebNN export has different terms. [Sana Sprint 0.6B](https://github.com/NVlabs/Sana/blob/main/docs/model_zoo.md) has a small denoiser, not a comparably small full browser model including its text encoder and decoder. Neither is presented as an automatic fallback.

## Customization path, not an in-browser training claim

The author demonstrates a real [SDXS DreamShaper Anime LoRA](https://huggingface.co/IDKiro/SDXS-512-DreamShaper-Anime/blob/2faf8a65496cf66f3927ec48ae0f2ba7dd943e39/README.md) against this exact base. It shows the adapter can alter the denoiser. Use that **base checkpoint**, not the ONNX pack, for an authorized GPU experiment with owned/licensed images and captions. Keep the reference/decode/scheduler fixed, retain held-out prompts, export a safetensors adapter, and check it still works at one step before comparing images. Standard LoRA training does not guarantee one-step quality survives. Do not execute or load an untrusted pickled adapter as a shortcut. If a real improvement wins, merge the adapter offline, export a fixed-shape ONNX graph with the same named contract, and treat it as a new named/revision-pinned pack, not an arbitrary URL or a silent upgrade. This patch does not train, install third-party adapters, or use hosted inference.

For a real quality decision, use identical HAL prompts and seeds **42, 137, 2026** across NanoDiffuser and SDXS. Save both original 512 PNGs. Compare count and left/right placement on the camera-and-bottle prompt, legibility and style on retro packaging, and silhouette consistency on a chrome n0body studio render. Report cold download, warm generation, memory symptoms and failures on the actual test hardware. A larger download alone is not a quality win; an enlarged PNG is not additional native detail.

## Verification

```sh
node --test tests/image-sdxs.test.mjs tools/hal-pages-release.test.mjs
PLAYWRIGHT_MODULE=/path/to/playwright CHROME=/path/to/chromium \
  IMAGE_PROOF_DIR=/path/to/proof node tests/image-sdxs.browser.cjs
```

Unit checks verify pin size, bounded/abortable asset reads, exact graph shape, separate Euler math and single resident session. The Chromium fixture denies external requests; it exercises selection, no-download default and unsupported-device branches, cancellation, a deterministic **synthetic** 512 PNG download through the actual worker/UI, and receipt after reload. The synthetic PNG is not a neural image. A supported-device real-weight A/B remains the promotion gate.
