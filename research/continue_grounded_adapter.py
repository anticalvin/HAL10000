"""Bounded style-specific V2 LoRA continuation and paired frozen-base/V1/V2 blind comparison."""
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import time

from train_grounded_adapter import BASE_ID, BASE_REV, BASE_BYTES, AutoModelForCausalLM, AutoTokenizer, PeftModel, torch
from train_grounded_adapter import bundle_rows, compact, emit, evaluate, form_batch, param_hash, prep, score, sha, write

V1_HASH = "51fce0d9dc4e4d81e46cc9db7d77e26d080c19ca7e90db9ee54e7a185f345db7"
V1_DATA = "3ff6f40b9652d11fcaffd84da421711dc28fdc9aeb0a51f0c96255d2dd51e510"
BASE_HASH = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
SEED, STEPS, BATCH, CAP, CTX, LR = 24019, 48, 2, 48, 448, 0.00025


def base_model(folder):
    return AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,torch_dtype=torch.float32,
                                               attn_implementation="sdpa")


def completion_loss(model, encoded):
    prompt, full = encoded
    tail = len(full)-len(prompt)
    tokens=torch.tensor([full],dtype=torch.long)
    # With one row there is no padding. Keep only the prediction logits used for the suffix.
    logits=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False,
                 logits_to_keep=tail+1).logits[0,:-1].float()
    return torch.nn.functional.cross_entropy(logits,tokens[0,-tail:])


def selection(v1, fresh, rng):
    # Small replay uses only V1 train to retain already learned route behavior.
    by_group = {}
    for row in v1["train"]:
        by_group.setdefault(row["group"], []).append(row)
    replay = []
    for g in sorted(by_group):
        replay.extend(rng.sample(by_group[g], 4 if g=="grounding" else 3))
    # Require no repeated ID, observable prompt, entity domain, or old audit/control replay.
    old = v1["train"]+v1["audit"]+v1["control"]
    old_ids = {x["id"] for x in old}
    old_inputs = {compact(x["messages"],True) for x in old}
    old_domains = {x["scenario"].split("/")[0] for x in old}
    for r in fresh["train"]+fresh["audit"]+fresh["control"]:
        assert r["id"] not in old_ids,("V2 reuses an old fixture ID",r["id"])
        assert compact(r["messages"],True) not in old_inputs,("V2 reuses an old prompt",r["id"])
        if r["split"]!="control":
            assert r["scenario"].split("/")[0] not in old_domains,("V2 must use a fresh scenario domain",r["id"])
    assert all(x["split"]=="train" for x in replay)
    return fresh["train"]+replay, [x["id"] for x in replay]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","v1-adapter","v1-data","data","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    pinned=args.base/"model.safetensors"
    assert pinned.stat().st_size==BASE_BYTES and sha(pinned)==BASE_HASH
    assert sha(args.v1_adapter/"adapter_model.safetensors")==V1_HASH
    assert sha(args.v1_data)==V1_DATA
    v1=bundle_rows(args.v1_data)
    fresh=bundle_rows(args.data)
    assert fresh["control"],"Fresh ordinary controls required"
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    train,replay=selection(v1,fresh,rng)
    eval_rows=fresh["audit"]+fresh["control"]
    tok=AutoTokenizer.from_pretrained(str(args.base),local_files_only=True)
    encoded={r["id"]:prep(tok,r,CTX,CAP) for r in train+eval_rows}
    args.out.mkdir(parents=True,exist_ok=False)
    base=base_model(args.base)
    model=PeftModel.from_pretrained(base,str(args.v1_adapter),is_trainable=True)
    allowed=[x for name,x in model.named_parameters() if "lora_" in name and x.requires_grad]
    assert allowed and len(allowed)==sum(p.requires_grad for p in model.parameters())
    optimizer=torch.optim.AdamW(allowed,lr=LR)
    before=param_hash(model.named_parameters(),False)
    adapter_initial=param_hash(model.named_parameters(),True)
    manifest={"schema":"hal-grounded-action-v2/1","base":{"id":BASE_ID,"revision":BASE_REV,"sha256":BASE_HASH},
              "parent_adapter_sha256":V1_HASH,"v1_fixture_sha256":V1_DATA,"v2_fixture_sha256":sha(args.data),
              "v2_trainer_sha256":sha(Path(__file__)),"seed":SEED,"steps":STEPS,"batch":BATCH,"lr":LR,
              "max_context":CTX,"cap":CAP,"cpu_threads":args.threads,"active_parameters":sum(p.numel() for p in allowed),
              "train_total":len(train),"replay_ids":replay,"train_groups":dict(Counter(r["group"] for r in train)),
              "fresh_audit":len(fresh["audit"]),"fresh_controls":len(fresh["control"]),"frozen_before_sha256":before,
              "scope":"experimental structured action route only; no app/runtime change; no tools executed",
              "microbatch":1,"gradient_checkpointing":True,"completion_logits_only":True,
              "batch_rule":"mean of the two per-example completion losses per step",
              "previous_attempt":"environment killed higher-memory 60-step plan before any update"}
    write(args.out/"manifest.json",manifest)
    emit("v2_trainer_booted",**manifest)
    model.train()
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    order=list(range(len(train)))
    rng.shuffle(order)
    j=0
    history=[]
    t0=time.monotonic()
    for step in range(1,STEPS+1):
        batch=[]
        for _ in range(BATCH):
            if j==len(order):
                rng.shuffle(order)
                j=0
            batch.append(train[order[j]]["id"]);j+=1
        optimizer.zero_grad(set_to_none=True)
        item_losses=[]
        for index,case in enumerate(batch):
            if step==1:
                emit("v2_first_microbatch",index=index+1,prompt_tokens=len(encoded[case][0]),total_tokens=len(encoded[case][1]))
            part=completion_loss(model,encoded[case])
            item_losses.append(float(part.detach()))
            (part/BATCH).backward()
            del part
        norm=float(torch.nn.utils.clip_grad_norm_(allowed,1.0))
        assert math.isfinite(norm) and norm>0
        optimizer.step()
        row={"step":step,"loss":round(sum(item_losses)/BATCH,6),"gradient_norm":round(norm,6),
             "batch_ids":batch,"seconds":round(time.monotonic()-t0,2)}
        history.append(row)
        if step==1:
            after_update=param_hash(model.named_parameters(),True)
            assert after_update!=adapter_initial
            emit("v2_first_optimizer_update",**row,before_sha256=adapter_initial,after_sha256=after_update)
        elif step%10==0:
            emit("v2_optimizer_progress",**row)
    after=param_hash(model.named_parameters(),False)
    assert after==before
    assert sha(args.v1_adapter/"adapter_model.safetensors")==V1_HASH
    model.gradient_checkpointing_disable()
    model.config.use_cache=True
    model.save_pretrained(args.out/"adapter",safe_serialization=True)
    adapter=args.out/"adapter"/"adapter_model.safetensors"
    manifest.update(frozen_after_sha256=after,adapter_sha256=sha(adapter),adapter_bytes=adapter.stat().st_size,
                    first_update_before_sha256=adapter_initial,first_update_after_sha256=after_update,
                    train_seconds=round(time.monotonic()-t0,2),
                    seen_train_cases=len({x for r in history for x in r["batch_ids"]}))
    write(args.out/"manifest.json",manifest)
    write(args.out/"losses.json",history)
    emit("v2_adapter_saved",sha256=manifest["adapter_sha256"],bytes=manifest["adapter_bytes"],
         frozen_base_verified=True,training_seconds=manifest["train_seconds"])
    del allowed,optimizer,model,base
    gc.collect()
    # Both adapters are independently reloaded from their portable artifacts on a fresh frozen base.
    model=PeftModel.from_pretrained(base_model(args.base),str(args.v1_adapter),adapter_name="v1",is_trainable=False)
    model.load_adapter(str(args.out/"adapter"),adapter_name="v2",is_trainable=False)
    with model.disable_adapter():
        base=evaluate(model,tok,eval_rows,encoded,CAP,"v2_fresh_baseline")
    model.set_adapter("v1")
    old=evaluate(model,tok,eval_rows,encoded,CAP,"v2_fresh_v1")
    model.set_adapter("v2")
    new=evaluate(model,tok,eval_rows,encoded,CAP,"v2_fresh_v2")
    captures={"baseline":base,"v1":old,"v2":new}
    write(args.out/"raw-results.json",captures)
    for tag,vals in captures.items():
        (args.out/(f"predictions-{tag}.jsonl")).write_text("".join(compact({"id":r["id"],"output":r["actual"]})+"\n" for r in vals))
    report={"schema":manifest["schema"],**{tag:score(vals) for tag,vals in captures.items()},
            "promotion_recommended":False,"browser_run":False,
            "notes":["V2 evaluated only on the freshly specified V2 audit and controls; V1 audit not reused.",
                     "All three fresh-blind scoring runs used identical prompts, cap and FP32 CPU compute.",
                     "A stronger scoped adapter would still need fresh real-source and browser gates."]}
    write(args.out/"report.json",report)
    emit("v2_blind_complete",stats={k:{r:report[k][r]["exact"] for r in ("audit","control")} for k in captures})


if __name__=="__main__":
    main()
