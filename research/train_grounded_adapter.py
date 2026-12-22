"""Offline SmolLM2-135M LoRA experiment. Only final synthetic observable actions are supervised."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import peft
from peft import LoraConfig, PeftModel, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE_BYTES = 269060552
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TAG = "hal-grounded-action-lora/1"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(event, **details):
    print(json.dumps({"event": event, **details}, ensure_ascii=False), flush=True)


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def compact(value, canon=False):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=canon)


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"unsupported JSON constant {value}")


def decode_object(text):
    try:
        value = json.loads(text, object_pairs_hook=reject_duplicate_keys, parse_constant=reject_constant)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def bundle_rows(path):
    by_split = defaultdict(list)
    seen_ids, partitions, fingerprints = set(), {}, set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line, object_pairs_hook=reject_duplicate_keys)
        split = r["split"]
        assert split in {"train", "audit", "control"}, (n, split)
        assert r["id"] not in seen_ids, (n, "duplicate ID")
        seen_ids.add(r["id"])
        # Broad skills are intentionally present on both sides; scenario domains must not cross splits.
        domain = r["scenario"].split("/", 1)[0]
        assert domain not in partitions or partitions[domain] == split, (n, "scenario domain leaks across splits")
        partitions[domain] = split
        msg = r["messages"]
        assert msg and msg[-1]["role"] == "user", (n, "turns must end with a user role")
        for m in msg:
            assert m["role"] in {"system", "user", "assistant", "tool"} and isinstance(m["content"], str)
            assert "<|im_start|>" not in m["content"] and "<|im_end|>" not in m["content"], (n, "embedded model control token")
        assert isinstance(r["expected"], (str, dict))
        prompt = " ".join(compact(msg).casefold().split())
        assert prompt not in fingerprints, (n, "duplicate prompt")
        fingerprints.add(prompt)
        by_split[split].append(r)
    assert by_split["train"] and by_split["audit"], "Need both train and held-out audit records"
    return by_split


def param_hash(named, adapter):
    h = hashlib.sha256()
    for name, x in named:
        if ("lora_" in name) != adapter:
            continue
        h.update(name.encode("utf-8") + b"\0")
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prep(tok, record, max_context, cap):
    messages = record["messages"]
    expected = record["expected"]
    answer = expected if isinstance(expected, str) else compact(expected)
    prefix = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    full = tok.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=True)
    assert full[:len(prefix)] == prefix, f"Template prefix differs for {record['id']}"
    assert 0 < len(prefix) < len(full) <= max_context, (record["id"], len(prefix), len(full))
    # EOS is included in the supervised completion. Trailing template newline is not.
    completion = full[len(prefix):]
    pos = completion.index(tok.eos_token_id)
    end = len(prefix) + pos + 1
    assert end - len(prefix) <= cap, (record["id"], "target exceeds shared generation cap")
    return prefix, full[:end]


def form_batch(tok, parts):
    width = max(len(ids) for _, ids in parts)
    inputs, masks, labels = [], [], []
    for prompt, ids in parts:
        extra = width - len(ids)
        inputs.append(ids + [tok.eos_token_id] * extra)
        masks.append([1] * len(ids) + [0] * extra)
        labels.append([-100] * len(prompt) + ids[len(prompt):] + [-100] * extra)
    return {key: torch.tensor(values) for key, values in (("input_ids", inputs), ("attention_mask", masks), ("labels", labels))}


def normalize_literal(x):
    return " ".join(x.casefold().split()).strip(" .!?'\"")


def result(exp, generated):
    if isinstance(exp, str):
        match = normalize_literal(exp) == normalize_literal(generated)
        return {"parsed_contract":None, "exact":match, "action_correct":None, "body_correct":match,
                "evidence_correct":None, "unexpected_citation":False}
    got = decode_object(generated)
    expected_ids = exp.get("evidence_ids", [])
    unusual_reference = bool(set(re.findall(r"(?:\[|\")([Ss]\d+)(?:\]|\")", generated)) - set(expected_ids))
    if got is None:
        return {"parsed_contract":False, "exact":False, "action_correct":False, "body_correct":False,
                "evidence_correct":False, "unexpected_citation":unusual_reference}
    action_expected = exp.get("action")
    action_ok = got.get("action") == action_expected
    body_ok = action_ok
    if action_expected == "tool":
        body_ok = body_ok and got.get("tool") == exp.get("tool") and compact(got.get("args"), True) == compact(exp.get("args"), True)
    if action_expected == "answer":
        body_ok = body_ok and got.get("answer") == exp.get("answer")
    evidence_ok = got.get("evidence_ids", []) == expected_ids
    return {"parsed_contract":True, "exact":compact(got,True)==compact(exp,True), "action_correct":action_ok,
            "body_correct":body_ok, "evidence_correct":evidence_ok, "unexpected_citation":unusual_reference}


@torch.inference_mode()
def evaluate(model, tok, rows, encoded, cap, status):
    model.eval()
    out = []
    for record in rows:
        prompt, supervised = encoded[record["id"]]
        length = len(prompt)
        x = torch.tensor([prompt])
        start = time.monotonic()
        ids = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=cap,
                             do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        got = ids[0,length:].tolist()
        text = tok.decode(got, skip_special_tokens=True).strip()
        out.append({"id":record["id"],"split":record["split"],"scenario":record["scenario"],"group":record["group"],
                    "expected":record["expected"],"actual":text,"output_tokens":len(got),"prompt_tokens":length,
                    "ms":round((time.monotonic()-start)*1000,2),**result(record["expected"],text)})
    emit(status, total=len(out), exact=sum(r["exact"] for r in out))
    return out


def score(rows):
    out = {}
    for name in sorted({"all"} | {r["split"] for r in rows} | {r["scenario"] for r in rows}):
        rs = [r for r in rows if name in {"all",r["split"],r["scenario"]}]
        out[name] = {
            "total":len(rs),"exact":sum(r["exact"] for r in rs),"parsed_json":sum(r["parsed_contract"] is True for r in rs),
            "correct_action":sum(r["action_correct"] is True for r in rs),"correct_body":sum(r["body_correct"] is True for r in rs),
            "matching_evidence":sum(r["evidence_correct"] is True for r in rs),
            "unexpected_citations":sum(r["unexpected_citation"] for r in rs),
            "output_tokens":sum(r["output_tokens"] for r in rs), "median_ms":round(statistics.median(r["ms"] for r in rs),2),
        }
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--steps",type=int,default=72)
    cli.add_argument("--batch",type=int,default=2)
    cli.add_argument("--threads",type=int,default=3)
    cli.add_argument("--seed",type=int,default=24017)
    cli.add_argument("--max-context",type=int,default=384)
    cli.add_argument("--max-new",type=int,default=56)
    cli.add_argument("--smoke",action="store_true",help="Train specified number of steps, skip full audit; never a release")
    args = cli.parse_args()
    assert 1 <= args.steps <= 240 and 1 <= args.batch <= 8 and 1 <= args.threads <= 9
    assert 64 <= args.max_context <= 1024 and 12 <= args.max_new <= 96
    weights = args.base/"model.safetensors"
    assert weights.stat().st_size == BASE_BYTES, "Base file differs from pinned metadata size"
    cfg = json.loads((args.base/"config.json").read_text())
    assert cfg.get("model_type") == "llama" and cfg.get("hidden_size") == 576
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True,exist_ok=False)
    rows = bundle_rows(args.data)
    all_rows = sum(rows.values(),[])
    tok = AutoTokenizer.from_pretrained(str(args.base),local_files_only=True)
    encoded = {r["id"]:prep(tok,r,args.max_context,args.max_new) for r in all_rows}
    base = AutoModelForCausalLM.from_pretrained(str(args.base),local_files_only=True,torch_dtype=torch.float32,
                                               attn_implementation="sdpa")
    model = get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,task_type="CAUSAL_LM",
                                          target_modules=MODULES))
    model.peft_config["default"].base_model_name_or_path=BASE_ID
    model.peft_config["default"].revision=BASE_REV
    frozen_before = param_hash(model.named_parameters(),False)
    trainable = [p for name,p in model.named_parameters() if p.requires_grad and "lora_" in name]
    assert len(trainable) == sum(1 for p in model.parameters() if p.requires_grad), "Non-adapter parameters may update"
    meta = {"schema":TAG,"base":{"id":BASE_ID,"revision":BASE_REV,"sha256":sha(weights),
           "bytes":weights.stat().st_size,"precision":"fp32 for CPU compute"},
           "seed":args.seed,"steps":args.steps,"batch":args.batch,"max_context":args.max_context,
           "max_new_tokens":args.max_new,"split_counts":{k:len(v) for k,v in rows.items()},
           "data_sha256":sha(args.data),"trainer_sha256":sha(Path(__file__)),
           "trainable_parameters":sum(p.numel() for p in trainable),
           "base_parameters":sum(p.numel() for name,p in model.named_parameters() if "lora_" not in name),
           "rank":8,"lora_alpha":16,"target_modules":MODULES,"optimizer":"AdamW","learning_rate":0.0004,
           "device":"CPU","threads":args.threads,"torch":torch.__version__,"transformers":transformers_version,
           "peft":peft.__version__,"smoke":args.smoke,"frozen_before_sha256":frozen_before}
    write(args.out/"manifest.json",meta)
    emit("trainer_booted",**meta)
    opt = torch.optim.AdamW(trainable,lr=meta["learning_rate"])
    model.train()
    model.config.use_cache=False
    train = rows["train"]
    order = list(range(len(train)))
    rng.shuffle(order)
    j=0
    exact_seen=Counter()
    losses=[]
    first_before=param_hash(model.named_parameters(),True)
    t0=time.monotonic()
    for step in range(1,args.steps+1):
        idx=[]
        for _ in range(args.batch):
            if j == len(order):
                rng.shuffle(order)
                j=0
            idx.append(order[j]); j+=1
        batch_ids=[train[i]["id"] for i in idx]
        exact_seen.update(batch_ids)
        opt.zero_grad(set_to_none=True)
        loss=model(**form_batch(tok,[encoded[case] for case in batch_ids])).loss
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(trainable,1.0))
        assert math.isfinite(grad) and grad > 0
        opt.step()
        row={"step":step,"loss":round(float(loss.detach()),6),"gradient_norm":round(grad,6),
             "batch_ids":batch_ids,"seconds":round(time.monotonic()-t0,2)}
        losses.append(row)
        if step == 1:
            first_after=param_hash(model.named_parameters(),True)
            assert first_before != first_after
            emit("first_optimizer_update",**row,before_sha256=first_before,after_sha256=first_after)
        elif step%8 == 0 or step == args.steps:
            emit("optimizer_progress",**row)
    model.config.use_cache=True
    frozen_after=param_hash(model.named_parameters(),False)
    assert frozen_before == frozen_after, "Base changed!"
    model.save_pretrained(args.out/"adapter",safe_serialization=True)
    adapter_file=args.out/"adapter"/"adapter_model.safetensors"
    meta.update(frozen_after_sha256=frozen_after,first_update_before_sha256=first_before,
                first_update_after_sha256=first_after,adapter_sha256=sha(adapter_file),
                adapter_bytes=adapter_file.stat().st_size,seen_train_cases=len(exact_seen),
                steps_completed=len(losses),train_seconds=round(time.monotonic()-t0,2))
    write(args.out/"manifest.json",meta)
    write(args.out/"losses.json",losses)
    emit("adapter_saved",sha256=meta["adapter_sha256"],bytes=meta["adapter_bytes"],
         train_seconds=meta["train_seconds"],frozen_base_verified=True)
    if args.smoke:
        return
    audit = rows["audit"] + rows["control"]
    # Disable the adapter for the baseline; the frozen model is bit-identical to before training.
    with model.disable_adapter():
        before=evaluate(model,tok,audit,encoded,args.max_new,"baseline_evaluated")
    after=evaluate(model,tok,audit,encoded,args.max_new,"adapter_evaluated")
    write(args.out/"raw-results.json",{"baseline":before,"adapter":after})
    for name,captures in (("predictions-baseline",before),("predictions-adapter",after)):
        (args.out/(name+".jsonl")).write_text("".join(compact({"id":r["id"],"output":r["actual"]})+"\n" for r in captures))
    del opt,loss,trainable,base,model
    gc.collect()
    fresh=AutoModelForCausalLM.from_pretrained(str(args.base),local_files_only=True,torch_dtype=torch.float32,
                                                attn_implementation="sdpa")
    reopened=PeftModel.from_pretrained(fresh,str(args.out/"adapter"),is_trainable=False)
    smoke_rows=audit[:2]+rows["control"][:1]
    reloaded=evaluate(reopened,tok,smoke_rows,encoded,args.max_new,"portable_reload")
    lookup={r["id"]:r["actual"] for r in after}
    assert all(r["actual"] == lookup[r["id"]] for r in reloaded), "Reopened adapter outputs do not match"
    del fresh,reopened
    s0,s1=score(before),score(after)
    repaired=[b["id"] for a,b in zip(before,after,strict=True) if not a["exact"] and b["exact"]]
    regressed=[b["id"] for a,b in zip(before,after,strict=True) if a["exact"] and not b["exact"]]
    more_factual=sum(r["exact"] for r in after if isinstance(r["expected"],dict) and r["expected"].get("action") in {"answer","abstain"}) > sum(
                         r["exact"] for r in before if isinstance(r["expected"],dict) and r["expected"].get("action") in {"answer","abstain"})
    report={"schema":TAG,"baseline":s0,"adapter":s1,"repaired":repaired,"regressed":regressed,
            "reloaded_ids":[r["id"] for r in reloaded],"improved_exact_grounding":more_factual,
            "promotion_recommended":False,
            "notes":["Behavior tested in local CPU FP32, not browser q4.", "Synthetic scoped action experiment only.",
                     "Scenario-domain-disjoint fixture does not establish all real-world behavior.", "No model-generated tools ran."]}
    write(args.out/"report.json",report)
    emit("complete",**report)


if __name__ == "__main__":
    main()
