# Short HAL training loops without testing on the release holdout

Two prior offline runs show where the wait comes from. V1 took 193.97 s to
train, 118.16 s to decode the unchanged base and 49.85 s to decode the adapter.
The V2 experiment took 243.09 s to train and 117.64 / 69.63 / 82.49 s to decode
the base, V1 and V2 respectively. These are observations in that CPU run, not
a promise of savings everywhere. Repeated candidate trials on **the same**
development inputs need not decode that frozen reference every time. A
different fixture, worker, decode budget or checkpoint creates a different key.

## One small iteration

1. Pin the cached HAL 135M base and an existing adapter. Record sources and
   exclude all training and sealed benchmark prompts from DEV. The supplied
   eight DEV cases are known to the developer and **not blind evidence**.
   The overlap guard catches duplicate IDs and canonically normalized prompts;
   it does not prove there are no paraphrases.
2. Use bounded training (for example, 24 actual optimizer steps) with portable
   intermediate candidates at steps 8, 16 and 24. Write a candidate manifest
   with step, seed, training-data SHA, parent-adapter SHA and new adapter SHA.
   Preserve the last good checkpoint until every new output is verified.
3. Capture raw DEV completions using the same frozen runtime, prompts, and
   cap. Reuse the cached frozen reference only on an exact key match. Screen
   early for unauthorized tools, malformed protocol, action regressions and
   a missing action class, including an adapter that simply abstains
   everywhere. A model proposal stays inert; the screen never runs it.
4. Shortlist or stop only on DEV. A screen pass simply permits another DEV
   trial. Separately run existing promotion evaluation once on the selected
   checkpoint with blind data, source-backed correctness, ordinary controls
   and the actual quantized browser/device behavior. Do not sweep against
   blind results, and do not promote weights from this utility.

## Offline command contract

Create a runtime profile with fields such as these (record the actual runner
and pinned local hardware identity, not a guessed setup):

```json
{"backend":"cpu","runtime":"torch 2.7.1+cpu; transformers 4.52.4; peft 0.15.2",
 "hardware":"this specific local CPU runner","dtype":"fp32","threads":2,
 "do_sample":false,"max_new_tokens":32,"seed":24019}
```

A metadata-only call with no capture flags prints the content-addressed key.
Pass all source data partitions as exclusions; an existing combined fixture
may be supplied in both groups. Exclusions are read only for ID/prompt
overlap and file digest: their expected labels are not graded by the tool.
No model starts. Supply all additional runtime-affecting assets, e.g. an
explicit Jinja template, if the runner uses them.

```sh
python -B research/hal_dev_screen.py \
  --dev research/evals/hal-dev-route-screen-v1.jsonl \
  --training "$TRAIN" --sealed "$BLIND_EXCLUSION" \
  --base "$LOCAL_MODEL/model.safetensors" --runner "$PINNED_RUNNER" \
  --profile "$PROFILE" --cache-dir "$LOCAL_CACHE" \
  --asset "$LOCAL_MODEL/config.json" \
  --asset "$LOCAL_MODEL/generation_config.json" \
  --asset "$LOCAL_MODEL/tokenizer.json" \
  --asset "$LOCAL_MODEL/tokenizer_config.json"
```

Point `--base` at the actual local model weight filename. Each explicit capture
uses `{"schema":"hal-dev-capture/1","kind":"baseline","dev_key":"…", "checkpoint_sha256":"…","results":[{"id":"…","output":"raw model text"}]}`.
For the frozen baseline use its weights digest and append `--record-baseline
"$BASELINE_CAPTURE"` once. For an intermediate adapter use kind `candidate`
and its weights digest, and append `--candidate "$CANDIDATE_CAPTURE"
--checkpoint "$ADAPTER_SAFETENSORS"`. Captures must contain every expected
DEV ID exactly once. Bad keys, conflicting or corrupt caches, or wrong
checkpoint bytes fail closed. Exit 1 from candidate mode means the early
screen rejected the candidate; it does not start another run.

The screen evaluates action/argument policy only, not whether a free-text
claim is factually sound. A cached capture is evidence from its original
runner, not a new inference or a signed attestation.
