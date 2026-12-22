# HAL SDXS: prepare once, fit offline

Use one **explicitly approved NVIDIA CUDA machine** with a compatible existing Python GPU environment. This does not start a cloud job, upload anything, change the site or switch the model default. On a machine without CUDA, use check mode only.

Use [the trainer from #26](https://github.com/anticalvin/HAL10000/pull/26) and, for independent review, [the evaluator from #24](https://github.com/anticalvin/HAL10000/pull/24). The [kit manifest](../research/sdxs-offline-kit.json) pins both code commits and the 11 files the existing fitter actually uses. Use distinct local checkouts at those commits; keep experiment output outside the Git repo.

| Plan | Exact bytes from official model file metadata |
| --- | ---: |
| [Pinned SDXS source](https://huggingface.co/api/models/IDKiro/sdxs-512-dreamshaper/tree/76f720262bb051da75666b22c902a78c8e16c763?recursive=true), nine files | 1,756,872,535 |
| [Pinned TAESD](https://huggingface.co/api/models/madebyollin/taesd/tree/614f76814bbe30edbe2e627ace1c2234c81a2c0e?recursive=true), two files | 9,793,889 |
| Unique payload | **1,766,666,424 (1.77 GB / 1.65 GiB)** |

Reserve **at least 6 GB** on the kit volume for one-time staging. Same-volume hard links reuse the cache’s data; plain copies may take about **3.53 GB** combined with the cache. The Python/CUDA environment, later export files, GPU memory and output runs are separate. The browser’s inference export is not this trainable pack. Review [SDXS](https://huggingface.co/IDKiro/sdxs-512-dreamshaper), [its DreamShaper parent](https://huggingface.co/Lykon/dreamshaper-8) and [TAESD](https://huggingface.co/madebyollin/taesd) terms and attribution first. Keep applicable notices beside the kit, not inside the fitter’s minimal snapshot directories.

## 1. One-time runner

Set the three paths. By default, the block verifies metadata and the trainer checkout only, without CUDA, extra packages or network access. On the approved GPU machine, after instruction to download and rights review, run the same block with **HAL_PROVISION=approved** and **HAL_RIGHTS_REVIEWED=yes** already exported. This is the only network stage. [The Hub download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download) explains immutable revisions and file allowlists; [its cache guide](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache) explains why the runner uses regular files rather than snapshot symlinks.

~~~bash
export HAL_TRAINER="${HAL_TRAINER:-/absolute/path/to/hal-trainer}"
export HAL_KIT_SPEC="${HAL_KIT_SPEC:-/absolute/path/to/research/sdxs-offline-kit.json}"
export HAL_KIT="${HAL_KIT:-$HOME/hal-sdxs-offline}"

python -B - <<'PY'
import json, os, shutil, subprocess, sys
from pathlib import Path

trainer, spec_path, kit = (Path(os.environ[k]).expanduser().resolve()
                           for k in ("HAL_TRAINER", "HAL_KIT_SPEC", "HAL_KIT"))
spec = json.loads(spec_path.read_text(encoding="utf-8"))
commit = subprocess.check_output(["git", "-C", str(trainer), "rev-parse", "HEAD"], text=True).strip()
if spec["schema"] != "hal-sdxs-offline-kit/1" or commit != spec["trainer_commit"]:
    raise SystemExit("Use the exact trainer checkout named by the kit manifest.")
if subprocess.check_output(["git", "-C", str(trainer), "status", "--porcelain"], text=True):
    raise SystemExit("Use a clean trainer checkout; do not discard someone else’s work.")
sys.path.insert(0, str(trainer / "research"))
from sdxs_image_fit import BASE_FILES, VAE_FILES, require_deps, sha_file
from sdxs_image_pilot import BASE, TAESD, write_json

parts = [("base", BASE, BASE_FILES), ("taesd", TAESD, VAE_FILES)]
total = 0
for key, identity, allow in parts:
    part = spec[key]
    if ((part["repo"], part["revision"]) != identity or set(part["files"]) != allow
            or sum(f["bytes"] for f in part["files"].values()) != part["bytes"]):
        raise SystemExit(f"Kit manifest disagrees with trainer: {key}.")
    total += part["bytes"]
if total != spec["expected_payload_bytes"]:
    raise SystemExit("Kit size disagreement.")
print(f"Reviewed trainer {commit[:12]}; 11 selected files, {total:,} bytes.")
if os.environ.get("HAL_PROVISION") != "approved":
    print("Check only: no GPU probe, ML packages or network access.")
    raise SystemExit(0)

lock_file = kit / "lock.json"
if lock_file.exists():
    print("Lock already exists. Reuse it offline; no Hub request made.")
    raise SystemExit(0)
if os.environ.get("HAL_RIGHTS_REVIEWED") != "yes":
    raise SystemExit("Stop for model/use-rights review before acquiring any files.")
require_deps()
import torch
if sys.byteorder != "little" or not torch.cuda.is_available():
    raise SystemExit("No supported local CUDA device. No checkpoints acquired.")
x = torch.ones((16, 16), device="cuda", dtype=torch.float16)
y = x @ x
torch.cuda.synchronize()
if not torch.isfinite(y).all().item() or y[0, 0].item() != 16:
    raise SystemExit("CUDA FP16 smoke failed. No checkpoints acquired.")
free, total_vram = torch.cuda.mem_get_info()
print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda, "GPU bytes free/total", free, total_vram)
kit.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(kit).free < 6_000_000_000:
    raise SystemExit("Allow 6 GB free for one-time model staging, separate from the CUDA environment.")

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from huggingface_hub import snapshot_download
lock = {"schema": "hal-sdxs-lock/1", "rights_reviewed": True, "code_revision": commit}
for key, (repo, revision), allow in parts:
    src = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=sorted(allow),
                                 cache_dir=kit / "hub-cache", token=False))
    if src.name != revision:
        raise SystemExit("Hub returned a different revision.")
    dest = kit / "models" / key
    hashes = {}
    for name in sorted(allow):
        raw = (src / name).resolve(strict=True)
        fingerprint = spec[key]["files"][name]
        actual = sha_file(raw)
        if raw.stat().st_size != fingerprint["bytes"] or ("sha256" in fingerprint and fingerprint["sha256"] != actual):
            raise SystemExit(f"Wrong bytes for {repo}:{name}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or (target.exists() and sha_file(target) != actual):
            raise SystemExit(f"Conflicting file in snapshot: {target}")
        if not target.exists():
            try:
                os.link(raw, target)
            except OSError:
                with raw.open("rb") as source, target.open("xb") as copy:
                    shutil.copyfileobj(source, copy)
                if sha_file(target) != actual:
                    raise SystemExit(f"Incomplete copy: {target}")
        hashes[name] = actual
    if {str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()} != allow:
        raise SystemExit(f"Use a clean minimal snapshot: {dest}")
    lock[key] = {"repo": repo, "revision": revision, "path": str(dest), "files": hashes}
write_json(lock_file, lock)
print(f"Verified local model lock: {lock_file}. Close network access for fit runs.")
PY
~~~

The CUDA smoke checks a small FP16 operation and prints **observed** free VRAM; passing it does not prove the model fits. Use a network-disabled environment for the next stage. If you move the kit, update only the two absolute model paths in the lock; preserve the revisions and hashes. The fitter checks file hashes again on each run.

## 2. Smoke once, then run new rounds offline

On the approved CUDA machine, with the same reviewed trainer checkout and existing lock:

~~~bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1
test -f "$HAL_KIT/data/dataset.json" || python -B "$HAL_TRAINER/research/sdxs_image_pilot.py" prepare "$HAL_KIT/data"
python -B "$HAL_TRAINER/research/sdxs_image_pilot.py" dry-run "$HAL_KIT/data"
mkdir -p "$HAL_KIT/runs"
RUN_ID=geometry-smoke-001
STEPS=1
python -B "$HAL_TRAINER/research/sdxs_image_pilot.py" fit "$HAL_KIT/data" "$HAL_KIT/lock.json" \
  "$HAL_KIT/runs/$RUN_ID" --steps "$STEPS" --execute --rights-reviewed
~~~

The first round checks actual GPU execution, including pre-adapter and post-fit renders. It is **one optimizer update**, not one image: expect eight internal baseline/candidate pairs if the run completes. The 16 fitting images and four held-out geometry prompts are a wiring pilot, not proof of better photos, text or HAL identity.

For the next round set a new **RUN_ID** and, if the first run passes, **STEPS=48** or a deliberate small budget. There is no downloads step, and no resume from last round’s adapter: each run starts from the same locked base. Keep the adapter, **run.json**, input lock, dataset manifest and raw images under that ID. If CUDA runs out of memory, stop and report the failure; don’t fall back to a service or swap to another checkpoint silently.

## 3. Evaluate a real candidate separately

On a suitable, explicitly approved machine, verify a local merge of the successful adapter with the same parent U-Net; export and validate parity before measuring the browser candidate. [PEFT’s merge API](https://huggingface.co/docs/peft/en/package_reference/lora) is an export step, not evidence of quality or changes to the public model. Keep true baseline and candidate weight/export hashes and the fitter’s versioned training receipt.

Then set **HAL_EVALUATOR** to the exact evaluator checkout in the kit manifest:

~~~bash
mkdir -p "$HAL_KIT/review"
python -B "$HAL_EVALUATOR/research/image_blind_panel.py" plan > "$HAL_KIT/review/captures.json"
~~~

That produces a **fill-in plan only**: 8 frozen prompts × 2 seeds = **16 comparisons and 32 native PNGs**. Capture both real exports at the same exact prompt, input latent, seed, runtime, sampler and resolution, without post-processing. Fill the manifest with filenames and hashes plus the candidate’s recorded training receipt and parent. Do not train on those prompts or reuse the eight toy pairs.

~~~bash
python -B "$HAL_EVALUATOR/research/image_blind_panel.py" prepare \
  "$HAL_KIT/review/captures.json" "$HAL_KIT/review/blind-panel" "$HAL_KIT/review/reveal-key.private.json"
python -B "$HAL_EVALUATOR/research/image_blind_panel.py" score \
  "$HAL_KIT/review/blind-panel/ratings-complete.json" "$HAL_KIT/review/reveal-key.private.json"
~~~

Only hand reviewers the blind panel; keep the key private until complete ratings return. A win here is reason to run a second independent set and real-device performance checks, not permission to change the default. On the shared cloud, the only executed steps are model-free checkout/manifest, corpus and plan verification. No CUDA run, weight download, upload or deployment occurred.
