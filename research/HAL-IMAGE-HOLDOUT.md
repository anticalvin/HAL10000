# HAL image derivatives: frozen paired review

This is an **opt-in audit**, not image training or an image generation report. It extends the existing [native NanoDiffuser evidence](NANODIFFUSER-PARITY.md) by using the same decoded-raster check and adding a weight-only, blinded, multi-case review. The existing prompt/decoder/repeat comparison stays unchanged. No model files, network inference, publication, or application changes are involved.

## What to hold out

[hal-image-holdout-v1](fixtures/hal-image-holdout-v1.json) has eight short original briefs and predeclared seeds **1009 and 4507**, so there are 16 matched native PNG pairs. Both arms get precisely the same prompt and raw initial latent for a pair. Never train on these prompts, their rendered results, or matched revisions. Freeze the candidate before reviewing the holdout. After people have seen the scores, this becomes a regression set, not a new blind test.

There are 48 separate human judgments per arm across count, relative position and occlusion, composition, palette, material, identity and text. The two HAL scenes keep one centered red point and the charcoal lens silhouette under different conditions; a red blob or repeated reflections do not earn identity credit. The label reads **HAL LAB** exactly, while an unrelated poster prohibits writing. [GenEval](https://arxiv.org/abs/2310.11513) and [T2I-CompBench](https://arxiv.org/abs/2307.06350) motivate checking compositional attributes separately. This small human panel is not a run of either published benchmark and does not use CLIP similarity or sharpness as a proxy for correct images.

The authored text does not rely on outside artwork or image licensing. The candidate/model's separate distribution conditions and training manifest still need review before any weights can be shared. A procedural or hybrid image may be an excellent result, but it is not evidence of a neural weight improvement.

## Run once on a device with the already-authorized local assets

The tester, not the script, captures the original 512×512 opaque RGB/RGBA PNGs from the baseline and adapted model. Keep the same tokenizer/decoder, cached inputs, runtime, hardware, scheduler, precision, one-step CFG-off budget and no finishing/upscale. Plan a separate experiment for a different decoder, sampler, prompt or backend. Fingerprint the initial latent bytes before the U-Net on both arms; using the same integer seed alone does not prove a matching latent. Use the token IDs' actual effective input, without rewriting or truncation. If a case cannot produce a native PNG, record that failure and do not replace or omit it to make a smaller score.

From the repo root with Pillow already available:

```sh
python3 research/image_blind_panel.py plan > /path/to/run/captures.json
# Fill the manifest with observed settings, file fingerprints, both arms, and all PNGs.
python3 research/image_blind_panel.py prepare /path/to/run/captures.json \
  /path/to/new-review-only-panel /path/to/private-reveal-key.json
# Independent reviewer opens board.html; save a copy of ratings-template.json with every check filled.
python3 research/image_blind_panel.py score /path/to/completed-ratings.json \
  /path/to/private-reveal-key.json
```

Use a local run directory with the supplied capture PNGs and training receipt JSON. The candidate records its own weight fingerprint and the exact baseline as its parent. The tool checks the actual receipt file's SHA-256, every PNG file hash and decoded dimensions/opacity, matched settings, and every prompt/latent pair. Model provenance, measured latency and weights' use are operator-recorded, not cryptographically attested by a PNG. A separate native inference receipt still matters.

Share **only the panel directory** before review. The private key must be outside it. Each pair has randomized, unattributed sides and order; reviewer PNGs retain identical decoded RGB while removing metadata and filenames. Keep the original bytes elsewhere. The reviewer records each required item as **pass**, **fail**, or **unclear**, with optional **left**, **right**, or **tie** visual preference. The preference never overrides the objective checks. Raw incomplete, missing, or partially selected pairs do not score; unclear is not counted as a pass.

Take improvement to a new independent audit only when candidate check passes increase overall with no category loss and no disagreement about identical pixels. A small human panel is not a deployment gate by itself. Use a separate real-device check and a second reviewer before changing defaults. Toy cases may exercise the tooling with `--fixture`; they are prominently labeled and ineligible for a model claim.

## Verification without inference

```sh
python3 -m unittest discover -s research -p test_image_blind_panel.py
python3 -m unittest discover -s research -p test_nanodiffuser_evidence.py
```

The model-free end-to-end test uses intentionally synthetic color PNGs for all 16 pairs. It checks arm masking, exact RGB preservation, complete ratings, manifest drift, missing pairs, modified latents/prompt/decoder, PNG and receipt fingerprints, and fixture-only status. No actual image-model score is reported.
