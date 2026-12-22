"""Read-only, offline inspection of one pinned HAL training fixture; no tool execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path

BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE_SIZE = 269_060_552
ADAPTER_SIZE = 9_823_216
BASE_FILES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
PROFILES = {
    "v1": {
        "fixture": "3ff6f40b9652d11fcaffd84da421711dc28fdc9aeb0a51f0c96255d2dd51e510",
        "config": "106e83fcfa6fecd29ec4d87b440c9766f4680d90f3aae50a6fc28b5cf881e502",
        "weights": "51fce0d9dc4e4d81e46cc9db7d77e26d080c19ca7e90db9ee54e7a185f345db7",
        "max_new": 56,
    },
    "v2": {
        "fixture": "848027e728b1f4526db5577e38f669715bd4cdb469aeff072385c5f63f294bbd",
        "config": "8d19d7230e0b9531957b2d27a7f192f85df64b73e430373650e695405cfb1bbf",
        "weights": "7af897177ee31d5762071398ded76bbd0048441a3fb3a7e883a94e861330b3ef",
        "max_new": 48,
    },
}


def check_hash(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"{path.name}: unexpected byte count; use the pinned preview files")
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: SHA-256 did not match the pinned preview")


def find_case(fixture, name):
    rows = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]
    blind = {row["id"]: row for row in rows if row["split"] == "audit"}
    if name is not None and name not in blind:
        raise ValueError("Select an audit case listed in this matching fixture")
    return blind[name] if name is not None else None, sorted(blind)


def preflight(base, adapter, fixture, profile, name):
    meta = PROFILES[profile]
    check_hash(fixture, meta["fixture"])
    case, ids = find_case(fixture, name)
    for filename, digest in BASE_FILES.items():
        check_hash(base / filename, digest, BASE_SIZE if filename=="model.safetensors" else None)
    check_hash(adapter / "adapter_config.json", meta["config"])
    check_hash(adapter / "adapter_model.safetensors", meta["weights"], ADAPTER_SIZE)
    return ({
        "mode": "preflight-only",
        "experimental": True,
        "base": BASE_ID,
        "base_revision": BASE_REVISION,
        "base_weight_bytes": BASE_SIZE,
        "adapter": profile,
        "adapter_weight_bytes": ADAPTER_SIZE,
        "case_id": name,
        "audit_cases": ids,
        "model_loaded": False,
        "tools_executed": 0,
        "network_required": False,
    },case)


def generate(base, adapter, case, cap):
    # Only the explicitly requested opt-in path imports the inference runtime.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    frozen = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, torch_dtype=torch.float32,
                                                attn_implementation="sdpa")
    model = PeftModel.from_pretrained(frozen, str(adapter), local_files_only=True, is_trainable=False)
    model.eval()
    prompt = tokenizer.apply_chat_template(case["messages"], add_generation_prompt=True,
                                           tokenize=True, return_tensors="pt")
    with torch.inference_mode():
        decoded = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 do_sample=False, max_new_tokens=cap, use_cache=True,
                                 pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
    tokens = decoded[0,prompt.shape[1]:]
    return tokenizer.decode(tokens,skip_special_tokens=True).strip(),len(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    for name in ("base", "adapter-dir", "fixture"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--run", action="store_true", help="Generate exactly one audited fixture reply on local CPU")
    args=parser.parse_args()
    if args.run and not args.case:
        parser.error("--run requires an explicit --case from the matching held-out fixture")
    try:
        result,case = preflight(args.base,args.adapter_dir,args.fixture,args.profile,args.case)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
    if args.run:
        response,token_count=generate(args.base,args.adapter_dir,case,PROFILES[args.profile]["max_new"])
        result.update(mode="live-local-fixture-preview",model_loaded=True,
                      expected=case["expected"],raw_model_text=response,generated_tokens=token_count,
                      note="The reply is inert text. No model-proposed action is parsed, approved or executed.")
        result.pop("audit_cases")
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
