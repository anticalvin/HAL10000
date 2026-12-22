# HAL model promotion preflight

A faster experiment is not a new default. Run this offline on the training evidence
bundle. It downloads nothing, never runs model output, and never changes a selector,
uploads weights, or deploys.

    python3.11 -B research/model_promotion_gate.py --manifest "$EVIDENCE/promotion.json"

Exit 1 means blocked. Exit 0 means **manual review only**; the result always says
`may_change_default: false`. The synthetic [test bundle builder](../research/test_model_promotion_gate.py)
is an executable example, not observed model quality or device evidence.

## Same loop for each candidate

1. **Freeze first.** Pin the foundation ID and revision, current default’s
   checkpoint and browser package, the app commit, inference settings, and a
   fresh independent holdout. Keep training inputs disjoint. Record data and
   redistribution permissions. Train once with a known recipe; do not select
   or stop on the holdout.
2. **Merge, then export both sides the same way.** Retain the trainer receipt,
   comparable same-dtype float safetensors, the complete local browser
   packages, and the exporter’s receipts. The gate hashes actual files and
   compares named tensor bytes, not archive labels or metadata. Freeze accessory
   components. Archive the exporter code and its independently inspected,
   metadata-independent initializer fingerprints: a checksum for the zip,
   graph wrapper, or a generated manifest is not an initializer fingerprint.
3. **Measure the exact export, then review.** Run the matched quality suites and
   matched cold/warm workflows on physical desktop Chromium and iPhone Safari.
   Keep capture logs, exact weights, settings, and hardware together. Review
   failures and the underlying logs, verify permissions and applicable
   [AEGIS release requirements](../safety/STANDARD.md), and keep an independent
   experiment plus rollback before separately proposing any default switch.

**Text:** use the existing Core scorer format for same-prompt inference and
actual browser-route records. Require a selection gain, no lost case, all audit
cases passing, consistent paraphrases, and a passing browser route suite.
Deterministic app routing, source receipts, and calculator output do not count
as trained-weight gains.

**Images:** keep CLIP, VAE, tokenizer, and scheduler identical and compare only
a changed U-Net. Apply the existing image rubric to blind, paired review at
native 512px on the same seeds. A better mean cannot cover a worse case/seed
rubric item. A procedural fallback, caption, enlarged picture, desktop-only
PyTorch result, or preview on an emulator is not native browser proof. If
compatible hardware or verified foundation permissions are missing, do not
propose this as the shared default.

## Evidence contract

`promotion.json` uses schema `hal-model-promotion/1`, `lane` (`text` or `image`),
`foundation` (`id` and immutable `revision`), and references `rights`, `freeze`,
`fixture`, `training_ledger`, `training`, `comparison`, and `devices` (two).
It has `baseline` and `candidate` entries, each with `merged`, `browser_files` and
`export_receipt`. File references contain relative `path`, `bytes`, and `sha256`.
All files must already be inside the bundle. Browser file rows also contain
their package-relative `name` and component `role`. The canonical package
digest is SHA-256 of compact sorted JSON mapping each package name to
`[role,bytes,sha256]`.

- The rights report binds the pinned foundation and the training ledger to
  permissions and a license notice. The train ledger lists `{id,stimulus_sha256}`:
  hash compact JSON of normalized `[role,content]` turns for text, or the
  normalized native-resolution prompt as a JSON string for images. Keep subject
  families disjoint in addition to IDs and exact stimulus hashes.
- The freeze records an independent reviewer, UTC time, expected current
  default checkpoint/package hashes, exact fixture, training ledger, and app
  commit. The training receipt binds those to the code commit, before/after
  merged-file hashes, start/end time, method and positive optimizer steps.
- Each exporter receipt binds the merged file, the complete browser package,
  the exporter version digest, runtime ID and logical initializer digest.
  Baseline and candidate use the same exporter. The script verifies binding
  and rejects identical declared initializer fingerprints; it does not
  independently parse ONNX or attest who ran the exporter.
- Comparison binds both exact browser packages and the freeze. For text,
  include the paired `hal-quality-run/1` inference runs and `routes` records
  with the app commit. For images, include the existing paired rubric shape
  with `blind_human_review: true`. Do not use this preflight alone to claim a
  statistically significant improvement or global truthfulness.
- A `hal-physical-device-run/1` receipt binds the same app, frozen fixture,
  physical hardware/browser, and loaded package to each baseline/candidate
  sample. Accepted default routes are `transformers-wasm-q4` for text and
  `ort-webgpu-f16` for images. It needs the lane’s actual workflow checks,
  three cold and three warm samples per variant, zero crashes and critical
  failures, and no worse cold latency, warm p95, peak memory, or transfer
  bytes in the paired measurement. The checker validates the receipt,
  not the physical hardware itself. Never set proof fields from assumptions.

## Why V2 stays an experiment

    python3.11 -B research/model_promotion_gate.py --v2-pilot "$V2_PILOT_ZIP"

The original pilot archive can be inspected without loading its adapter. The
verified V2 adapter had real changed parameters, but three cases passed by V1
now fail. V2 proposed tools on 16 of 28 no-tool cases, including all eight direct
source cases. Its native CPU run has no merged/exported browser package or
physical-device proof. Keep the default untouched.
