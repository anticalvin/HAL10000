"""Upload only the bounded Nano candidate to the owner's existing private registry.
HF_TOKEN is injected by Actions; never print it or send it anywhere else.
"""
import hashlib
import json
import os
from pathlib import Path
from huggingface_hub import HfApi

ROOT=Path("nano-pilot")
REPO="junokira/HAL10000-Neural-Registry2"
run=os.environ["GITHUB_RUN_ID"]
sha=os.environ["GITHUB_SHA"]
if os.environ["GITHUB_REPOSITORY"]!="anticalvin/HAL10000" or not run.isdecimal() or len(sha)!=40:
    raise RuntimeError("Unexpected source run")
report=json.loads((ROOT/"report.json").read_text())
if report["status"]!="experimental-not-promoted" or report["base"]!="Qwen/Qwen2.5-Coder-0.5B-Instruct" or report["revision"]!="ea3f2471cf1b1f0db85067f1ef93848e38e88c25" or report["before_adapter_sha256"]==report["after_adapter_sha256"]:
    raise RuntimeError("No valid trained candidate")
def sha256(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
adapter=ROOT/"adapter"/"adapter_model.safetensors"
if sha256(adapter)!=report["adapter_file_sha256"] or adapter.stat().st_size>50*1024**2:
    raise RuntimeError("Adapter mismatch or unexpectedly large")
api=HfApi(token=os.environ["HF_TOKEN"])
if api.whoami().get("name")!="junokira":
    raise RuntimeError("Unexpected Hugging Face owner")
if not api.model_info(REPO).private:
    raise RuntimeError("Refusing nonprivate destination")
prefix=f"experiments/nano/run-{run}"
files=[ROOT/"report.json",adapter,ROOT/"adapter"/"adapter_config.json",ROOT/"LICENSE"]
manifest={"status":"experimental-not-promoted","base":report["base"],"revision":report["revision"],"license":"Apache-2.0","source_repository":"anticalvin/HAL10000","source_commit":sha,"source_run":run,"files":[{"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in files]}
(ROOT/"MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
files.append(ROOT/"MANIFEST.json")
from huggingface_hub import CommitOperationAdd
api.create_commit(repo_id=REPO,repo_type="model",operations=[CommitOperationAdd(path_in_repo=prefix+"/"+p.relative_to(ROOT).as_posix(),path_or_fileobj=str(p)) for p in files],commit_message="Archive HAL Nano experimental adapter from "+run)
print(json.dumps({"repository":REPO,"path":prefix,"status":"experimental-not-promoted","adapter_sha256":report["adapter_file_sha256"]}))
