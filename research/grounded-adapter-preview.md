# Inspect a real HAL adapter without starting any tools

This is a **local CPU diagnostic**, not a browser release, a model picker entry,
or a general-purpose assistant. Default invocation verifies file checksums and
lists the held-out cases; no model is loaded. Explicit `--run --case …` generates
one bounded reply. The result is JSON data containing raw model text and the
expected outcome. There is no route into HAL's action parser, search, code
runner, or artifact handling. Even a syntactically valid tool proposal remains
text; zero model-proposed actions run.

Use the existing pinned SmolLM2-135M base in a clean directory with the
verified `config.json`, `generation_config.json`, `tokenizer.json`,
`tokenizer_config.json`, `special_tokens_map.json` and `model.safetensors`.
Extract the matching fixtures and adapter from the private pilot package.
Use the already installed CPU environment from
`research/grounded-adapter-requirements.txt`. The preview never installs
dependencies or downloads models.

```sh
python -B -m unittest discover -s research -p test_preview_grounded_adapter.py -v
python -B research/preview_grounded_adapter.py --profile v2 --base "$BASE" \
  --adapter-dir "$V2_ADAPTER" --fixture "$V2_FIXTURE"
python -B research/preview_grounded_adapter.py --profile v2 --base "$BASE" \
  --adapter-dir "$V2_ADAPTER" --fixture "$V2_FIXTURE" --case v2-audit-direct-05 --run
```

Both V1 and V2 passed actual checksum validation. A local CPU replay of
`v2-audit-direct-05` generated 22 tokens with the real V2 weights and matched the
saved audit output exactly. The expected response was “4 s”, grounded in S3.
It instead proposed calculator input `7 * 9`. The preview reported the bad
proposal without invoking it. This is evidence the trained checkpoint is real
and a concrete reason **not to release it as HAL's default or tool router**.
In the fresh audit, V2 proposed tools for 16/28 cases meant to run none,
including seven proposals that passed the syntax check.

## Why this is not the browser's 360M q4

- The frozen 135M checkpoint is 269,060,552 B on disk in safetensors. Each
  trained adapter is 9,823,216 B and pins [the same 135M revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
  Its Q-projection LoRA matrices are `[8,576]` and `[576,8]`, from layers 0–29.
  The [publisher's 360M configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/config.json)
  uses width 960, 32 layers, and MLP width 2560 vs 1536 on 135M. Q-projection
  shapes alone require different adapter tensors. Sharing a vocabulary
  doesn't make them interchangeable.
- The pinned public [360M ONNX q4 graph](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/onnx/model_q4.onnx)
  is 387,943,246 B before tokenizer/runtime. At inspected HAL main
  `d882d6a`, [the worker](https://github.com/anticalvin/HAL10000/blob/d882d6ad681991687212b3273ba00e9eadbe12bc/index.html#L141)
  creates a full Transformers.js q4 pipeline; it does not attach native PEFT
  files. These are checked graph bytes, not a claim about device memory or
  live deployment revision.

## What a future browser release would actually require

Start from an independently accepted **135M** adapter. Merge it into the exact
pinned base, export a cached text-generation decoder, and quantize the resulting
graph. HAL has precedent in
[Code Forge](https://github.com/anticalvin/HAL10000/blob/d882d6ad681991687212b3273ba00e9eadbe12bc/.github/workflows/code-forge.yml#L30-L38),
which exports only a qualifying candidate. Follow
[PEFT's merge guidance](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)
and verify the final graph and all sidecars with the exact worker version.
The browser needs a separate opt-in profile with immutable files, advertised
cold-download size, cancellation, first-device checks, and a read-only output
sink outside the executive dispatcher. Delivery needs parity on exact outputs,
tool-policy denials, real-source coverage and ordinary controls before even
considering a rollout. No merge, ONNX/BF16 export, quantization, hosting or
browser inference was done here.
