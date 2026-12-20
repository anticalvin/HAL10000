#!/usr/bin/env python3
"""Archive a GitHub Actions training output, not a validated release."""
import hashlib
import json
import os
from pathlib import Path
from huggingface_hub import HfApi

ARTIFACT_DIRS = {
    "hal-code-forge-qwen": "coding/qwen",
    "hal-code-forge-smol": "coding/smollm2",
    "hal-core-g02-candidate": "dialogue/core-g02",
    "hal-core-g03-candidate": "dialogue/core-g03",
    "hal-core-g04-candidate": "dialogue/core-g04",
    "hal-core-g05-candidate": "dialogue/core-g05",
}
name = os.environ["SOURCE_ARTIFACT"]
if name not in ARTIFACT_DIRS:
    raise ValueError("Unknown training artifact")
run = os.environ["SOURCE_RUN_ID"]
sha = os.environ["SOURCE_SHA"]
assert run.isdecimal() and len(sha) == 40 and all(x in "0123456789abcdef" for x in sha.lower())
root = Path("artifact")
files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
if not files or not any(p.name == "report.json" for p in files):
    raise ValueError("Artifact missing evaluation report")
if sum(p.stat().st_size for p in files) > 2 * 1024**3:
    raise ValueError("Artifact too large")
checksums = []
for p in files:
    digest = hashlib.sha256()
    with p.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    checksums.append({
        "path": p.relative_to(root).as_posix(),
        "bytes": p.stat().st_size,
        "sha256": digest.hexdigest()
    })
manifest = {
    "status": "experimental-unvalidated",
    "source_repository": "anticalvin/HAL10000",
    "source_workflow_run": int(run),
    "source_commit": sha,
    "artifact": name,
    "files": checksums,
}
(root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
repo = "junokira/HAL10000-Neural-Registry2"
api = HfApi(token=os.environ["HF_TOKEN"])
identity = api.whoami()
account = identity.get("name", "unknown")
role = identity.get("auth", {}).get("accessToken", {}).get("role", "unknown")
print(json.dumps({"authenticated_account": account, "token_role": role, "expected_account": "junokira"}), flush=True)
if account != "junokira":
    raise SystemExit("HF_TOKEN belongs to a different account than the private registry owner.")
from huggingface_hub.errors import RepositoryNotFoundError
try:
    info = api.model_info(repo)
except RepositoryNotFoundError:
    raise SystemExit("Private registry inaccessible. Check HF_TOKEN account and repository read/write permissions; do not make the repository public.")
if not info.private:
    raise ValueError("Refusing upload to public repository")
path = f"experiments/{ARTIFACT_DIRS[name]}/run-{run}"
api.upload_folder(folder_path=str(root), repo_id=repo, repo_type="model", path_in_repo=path, commit_message=f"Archive {name} from GitHub run {run}")
print(json.dumps({"repository": repo, "path": path, "files": len(files), "status": "experimental-unvalidated"}))
