#!/usr/bin/env python3
"""Offline, frozen-base coding LoRA experiment. No model download or promotion."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
import random
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"research"))
from coding_core_fixture import FIXTURE, compact, payload
from coding_core_score import result, rows_from, verify

BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE_SHA = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
BASE_BYTES = 269060552
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 45127
STEPS, MICROS, RANK, LR, CONTEXT, MAX_NEW = 64, 2, 8, 0.0004, 384, 84

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def emit(event, **data):
    print(compact({"event":event,**data}),flush=True)

def save(path,value):
    pending=path.with_suffix(path.suffix+".tmp")
    pending.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    pending.replace(path)

def tensor_digest(model, trainable):
    h=hashlib.sha256()
    for name, p in model.named_parameters():
        if ("lora_" in name)!=trainable:
            continue
        h.update((name+"\0").encode())
        h.update(memoryview(p.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()

def prefix(tok,row):
    return tok.apply_chat_template(row["messages"],add_generation_prompt=True,tokenize=True)

def train_tokens(tok,row):
    if row["split"]!="train":
        raise ValueError("only train rows may be encoded with a supervision target")
    expected=row["expected"]
    ans=expected if isinstance(expected,str) else compact(expected)
    lead=prefix(tok,row)
    full=tok.apply_chat_template(row["messages"]+[{"role":"assistant","content":ans}],tokenize=True)
    if full[:len(lead)]!=lead:
        raise ValueError(f"chat template prefix mismatch: {row['id']}")
    stop=full.index(tok.eos_token_id,len(lead))+1
    tail=stop-len(lead)
    if not (0<tail<=MAX_NEW and stop<=CONTEXT):
        raise ValueError(f"fixed token budget exceeded: {row['id']}")
    return full[:stop],tail

def train_order(train,rng):
    order=list(range(len(train)))
    while True:
        rng.shuffle(order)
        for i in order:
            yield train[i]

def quality_report(rows,baseline,candidate):
    b,c=result(rows,baseline),result(rows,candidate)
    before,after=b["details"],c["details"]
    labels={row["id"]:row for row in rows}
    failed_controls=[i for i in before if labels[i]["split"]=="control" and before[i]["behavior"] and not after[i]["behavior"]]
    return {"baseline":b,"candidate":c,
            "gained_ids":[i for i in before if after[i]["behavior"] and not before[i]["behavior"]],
            "lost_ids":[i for i in before if before[i]["behavior"] and not after[i]["behavior"]],
            "control_regressions":failed_controls,
            "deployment":False,"coverage":"synthetic bounded code plus chat; no production or mobile claims"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2,3,4),default=2)
    p.add_argument("--fixture-only",action="store_true")
    p.add_argument("--resume-eval",action="store_true",
                   help="Load a completed checkpoint in --out and evaluate it without another optimization.")
    a=p.parse_args()
    if FIXTURE.read_bytes()!=payload():
        raise ValueError("checked curriculum does not match the generator")
    rows=rows_from(FIXTURE)
    counts=verify(rows)
    if a.fixture_only:
        emit("fixture_checked",split_counts=counts,data_sha256=sha(FIXTURE))
        return
    if a.base is None or a.out is None:
        p.error("--base and --out are required except in --fixture-only mode")
    weights=a.base/"model.safetensors"
    if weights.stat().st_size!=BASE_BYTES or sha(weights)!=BASE_SHA:
        raise SystemExit("base weights do not match the pinned local 135M checkpoint")
    # All model inputs are local paths; these flags also disable silent hub fallback.
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    import peft
    import torch
    import transformers
    from peft import LoraConfig,PeftModel,get_peft_model
    from transformers import AutoModelForCausalLM,AutoTokenizer

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    tok=AutoTokenizer.from_pretrained(str(a.base),local_files_only=True)
    learn=[r for r in rows if r["split"]=="train"]
    held=[r for r in rows if r["split"] in {"audit","control"}]
    train={r["id"]:train_tokens(tok,r) for r in learn}
    # Freeze held-out prompts and settings; their targets only enter scoring after both runs.
    held_tokens={r["id"]:prefix(tok,r) for r in held}
    if any(not 0<len(ids)<=CONTEXT for ids in held_tokens.values()):
        raise ValueError("held-out prompt exceeds matched context budget")

    def load_base():
        return AutoModelForCausalLM.from_pretrained(str(a.base),local_files_only=True,
                                                   torch_dtype=torch.float32,attn_implementation="sdpa")

    if not a.resume_eval:
        a.out.mkdir(parents=True,exist_ok=False)
        base=load_base()
        model=get_peft_model(base,LoraConfig(r=RANK,lora_alpha=2*RANK,lora_dropout=0,
                                             target_modules=MODULES,task_type="CAUSAL_LM"))
        active=[p for name,p in model.named_parameters() if p.requires_grad and "lora_" in name]
        if not active or len(active)!=sum(p.requires_grad for p in model.parameters()):
            raise RuntimeError("unexpected trainable base parameter")
        before=tensor_digest(model,False)
        adapter_start=tensor_digest(model,True)
        opt=torch.optim.AdamW(active,lr=LR)
        manifest={"schema":"hal-core-coding-lora/1","base_id":BASE_ID,"base_revision":BASE_REVISION,
                  "base_file_sha256":BASE_SHA,"base_bytes":BASE_BYTES,"seed":SEED,"train_steps_planned":STEPS,
                  "rank":RANK,"alpha":2*RANK,"learning_rate":LR,"modules":MODULES,
                  "optimizer":"AdamW","split_counts":counts,"train_groups":dict(Counter(r["group"] for r in learn)),
                  "data_sha256":sha(FIXTURE),"trainer_sha256":sha(Path(__file__)),
                  "max_context":CONTEXT,"new_token_budget":MAX_NEW,"micro_examples":MICROS,
                  "trainable_parameters":sum(p.numel() for p in active),
                  "frozen_before":before,"adapter_before":adapter_start,"torch":torch.__version__,
                  "transformers":transformers.__version__,"peft":peft.__version__,"threads":a.threads,
                  "no_tool_execution":True,"deploy_default":False}
        save(a.out/"manifest.json",manifest)
        emit("training_ready",**manifest)
        model.train()
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        samples=train_order(learn,rng)
        losses=[]
        start=time.monotonic()
        for step in range(1,STEPS+1):
            opt.zero_grad(set_to_none=True)
            ids_used=[]
            loss_items=[]
            for _ in range(MICROS):
                row=next(samples)
                ids_used.append(row["id"])
                ids,tail=train[row["id"]]
                tokens=torch.tensor([ids],dtype=torch.long)
                # Only predict completion and end-of-turn; do not materialize prompt vocabulary logits.
                logits=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False,
                             logits_to_keep=tail+1).logits[0,:-1].float()
                loss=torch.nn.functional.cross_entropy(logits,tokens[0,-tail:])
                loss_items.append(float(loss.detach()))
                (loss/MICROS).backward()
                del logits,loss
            norm=float(torch.nn.utils.clip_grad_norm_(active,1.0))
            if not math.isfinite(norm) or norm<=0:
                raise RuntimeError("invalid gradient")
            opt.step()
            sample={"step":step,"loss":round(statistics.mean(loss_items),6),"gradient_norm":round(norm,6),
                    "ids":ids_used,"seconds":round(time.monotonic()-start,2)}
            losses.append(sample)
            if step==1:
                after_first=tensor_digest(model,True)
                if after_first==adapter_start:
                    raise RuntimeError("optimizer did not update LoRA tensor")
                emit("first_weight_update",**sample,before=adapter_start,after=after_first)
            elif step%8==0 or step==STEPS:
                emit("training_progress",**sample)
        after=tensor_digest(model,False)
        if after!=before or sha(weights)!=BASE_SHA:
            raise RuntimeError("a frozen base value changed")
        model.gradient_checkpointing_disable()
        model.save_pretrained(a.out/"adapter",safe_serialization=True)
        data=a.out/"adapter"/"adapter_model.safetensors"
        manifest.update(frozen_after=after,first_update=after_first,adapter_sha256=sha(data),
                        adapter_bytes=data.stat().st_size,train_steps_completed=STEPS,
                        seen_train_examples=len(set(i for row in losses for i in row["ids"])),
                        train_seconds=round(time.monotonic()-start,2),peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        platform=sys.platform)
        save(a.out/"manifest.json",manifest)
        save(a.out/"losses.json",losses)
        emit("weights_saved",adapter_sha256=manifest["adapter_sha256"],steps=STEPS,
             train_seconds=manifest["train_seconds"])
        del model,base,opt,active
        gc.collect()

    manifest=json.loads((a.out/"manifest.json").read_text())
    data=a.out/"adapter"/"adapter_model.safetensors"
    if manifest["data_sha256"]!=sha(FIXTURE) or manifest["adapter_sha256"]!=sha(data):
        raise RuntimeError("saved adapter or data integrity failure")
    # Load one independent copy of the actual saved adapter for both comparator settings.
    model=PeftModel.from_pretrained(load_base(),str(a.out/"adapter"),is_trainable=False).eval()
    model.config.use_cache=True

    def measured(label):
        predictions=[]
        times=[]
        with torch.inference_mode():
            for i,row in enumerate(held,1):
                lead=held_tokens[row["id"]]
                x=torch.tensor([lead],dtype=torch.long)
                started=time.monotonic()
                output=model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,
                                      max_new_tokens=MAX_NEW,pad_token_id=tok.eos_token_id)
                decoded=tok.decode(output[0,len(lead):].tolist(),skip_special_tokens=True)
                times.append(round(1000*(time.monotonic()-started),2))
                predictions.append({"id":row["id"],"output":decoded})
                if i%12==0:
                    emit("heldout_progress",lane=label,done=i,total=len(held))
        (a.out/f"predictions-{label}.jsonl").write_text("".join(compact(x)+"\n" for x in predictions),encoding="utf-8")
        return predictions, {"rows":len(times),"median_ms":round(statistics.median(times),2),"per_turn_ms":times}

    with model.disable_adapter():
        baseline,bt=measured("baseline")
    candidate,ct=measured("candidate")
    report=quality_report(rows,baseline,candidate)
    report["cpu_generation"]={"baseline":bt,"candidate":ct,"equal_max_new_tokens":MAX_NEW,
                              "note":"actual CPU timing includes generation length, not mobile latency"}
    save(a.out/"report.json",report)
    emit("blinded_evaluation_done",baseline=report["baseline"]["metrics"],candidate=report["candidate"]["metrics"],
         control_regressions=report["control_regressions"],deployed=False)

if __name__=="__main__":
    main()
