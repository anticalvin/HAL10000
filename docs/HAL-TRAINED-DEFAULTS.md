# HAL-trained defaults: the short release loop

**Keep the current default until a trained candidate proves it is better on the exact browser package.** HAL identifies the selected upstream engine and whether it is loaded ([#22](https://github.com/anticalvin/HAL10000/pull/22)); a name, prompt, routing change, or successful app deploy is not a weight change. Keep text and images separate.

| Step | What to do | Owner |
| --- | --- | --- |
| **1. Freeze** | Record the exact current default, foundation revision, settings, app commit and old browser package. Register the rights, training/DEV split and fresh independent holdout. Give the trainer only training and DEV; keep blind cases/results with the reviewer. | Trainer + reviewer |
| **2. Train briefly; choose on DEV** | Save intermediate adapters, their parent and actual weight hashes, recipe, seed, data hashes and raw DEV outputs. Reuse the frozen baseline only when all cache inputs match. Stop early on wrong tools, malformed replies or blanket abstention. Check that DEV uses the intended host output contract before fitting. Pick **one** candidate on DEV and lock it before seeing blind scores. | Trainer |
| **3. Verify the exact candidate once** | Inspect the saved checkpoint and prove named tensors changed. Merge and export both arms with the same settings; pin the full quantized browser packages. Measure the locked candidate on a fresh blind set, with no tuning, reseeding, selecting the nicest outputs, or hiding failures. Keep the raw outputs and receipt. | Independent reviewer |
| **4. Decide and keep a way back** | Require the behavior and device gates below. A passing preflight only permits a manual review. Only a separate approved release can change the selector/asset manifest. Retain the exact previous profile and files so they can be switched back without retraining. | Release owner |

Once any blind result is seen, that set becomes regression evidence. If the candidate fails, keep the default, iterate on DEV, freeze a **new** blind set, and try once again. Do not use the blind set to pick a checkpoint or fix individual answers.

## One CLI entry path

Run these help commands first; they do not load models. Use the linked detailed contracts for exact arguments and evidence.

```sh
python3 -B research/hal_dev_screen.py --help
python3 -B research/preview_grounded_adapter.py --help
python3 -B research/sdxs_image_pilot.py fit --help
python3 -B research/image_blind_panel.py --help
python3 -B research/core_quality_gate.py --help
python3 -B research/model_promotion_gate.py --help
```

- **Text:** use the [early DEV screen](../research/dev-release-loop.md) ([#27](https://github.com/anticalvin/HAL10000/pull/27)) at bounded checkpoints. The [local adapter diagnostic](../research/grounded-adapter-preview.md) ([#25](https://github.com/anticalvin/HAL10000/pull/25)) checks pinned local files; `--run --case` makes one real bounded reply, with proposals kept as inert text. This is not the browser's Cortex model. V2 did change weights but made out-of-scope tool proposals; keep it experimental. Score the final matched replies and real routes using `core_quality_gate.py`. Check source-backed correctness, appropriate asks/holds, tool authorization and arguments, and ordinary replies. Exact host arithmetic or canned replies do not count as weight gains.
- **Images:** use the [local SDXS pilot](HAL-SDXS-TRAINING-PILOT.md) ([#26](https://github.com/anticalvin/HAL10000/pull/26)) to prepare/validate original data. Use the [offline runbook](HAL-SDXS-OFFLINE-RUNBOOK.md) ([#29](https://github.com/anticalvin/HAL10000/pull/29)) to reuse pinned local assets. Fit only after checking rights, a suitable local CUDA device, and the verified snapshots; otherwise stop. For final verification use the [native blind panel](../research/HAL-IMAGE-HOLDOUT.md) ([#24](https://github.com/anticalvin/HAL10000/pull/24)): `plan → prepare → score` at matched seeds and actual initial latents, with the same tokenizer, decoder and scheduler. Require prompt fidelity, not just sharpness. The [live SDXS preview](SDXS_IMAGE_PREVIEW.md) ([#23](https://github.com/anticalvin/HAL10000/pull/23)) is an **opt-in upstream comparison**, not HAL training, a quality verdict or a default change.
- **Final gate:** assemble the [promotion evidence contract](HAL-MODEL-PROMOTION.md) ([#28](https://github.com/anticalvin/HAL10000/pull/28)) and run `python3 -B research/model_promotion_gate.py --manifest "$EVIDENCE/promotion.json"`. It checks actual changed and exported files, rights, frozen tests and paired receipts from the physical desktop and iPhone workflows. An emulator, mocked worker, CPU-only preview, procedural PNG, or larger render does not establish that a trained browser model works on those devices. A pass still reports `may_change_default: false`.

## What to keep and check after release

Keep the immutable model/package IDs and hashes for **both** the last good default and the candidate, source and data rights, training/export logs, blind results, physical-device evidence, and the selector/app commit in the release record. Keep private weights and receipts with their authorized owner; commit reproducible code and public, rights-cleared receipts only. Don't overwrite the previous compatible artifact.

If a released route crashes, silently falls back, loses an agreed workflow, or regresses the safety/quality bar, restore the previous pinned profile and package. Verify the public app commit with the [HAL Pages checklist](HAL-PAGES-RELEASE.md), then verify the loaded model identity and its actual workflow on the intended devices. App byte verification and model/device verification are different checks.
