"""Evaluate an offline CPU adapter and its identical frozen base on HAL's prior behavior fixture."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

from train_grounded_adapter import BASE_ID, BASE_REV, BASE_BYTES, sha, write
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def generate(model, tokenizer, messages, cap=32):
    inp=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt")
    start=time.monotonic()
    out=model.generate(inp,attention_mask=torch.ones_like(inp),do_sample=False,max_new_tokens=cap,use_cache=True,
                       pad_token_id=tokenizer.eos_token_id,eos_token_id=tokenizer.eos_token_id)
    ids=out[0,inp.shape[1]:]
    return {"answer":tokenizer.decode(ids,skip_special_tokens=True).strip(),"elapsed_ms":round((time.monotonic()-start)*1000,2),
            "input_tokens":inp.shape[1],"output_tokens":len(ids)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--adapter",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    assert sha(a.base/"model.safetensors") == "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
    assert (a.base/"model.safetensors").stat().st_size == BASE_BYTES
    a.out.mkdir(exist_ok=False,parents=True)
    blob=a.fixture.read_bytes()
    selected=[x for x in map(json.loads,blob.splitlines()) if x["family"]!="route"]
    assert len(selected)==16 and len({row["id"] for row in selected})==len(selected)
    tok=AutoTokenizer.from_pretrained(str(a.base),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(a.base),local_files_only=True,torch_dtype=torch.float32,
                                             attn_implementation="sdpa")
    model=PeftModel.from_pretrained(model,str(a.adapter),is_trainable=False)
    model.eval()
    batches={"baseline":[],"adapter":[]}
    for i,case in enumerate(selected):
        for name in (("baseline","adapter") if i%2==0 else ("adapter","baseline")):
            context=model.disable_adapter() if name=="baseline" else nullcontext()
            with context:
                result={"id":case["id"],**generate(model,tok,case["turns"])}
            batches[name].append(result)
        print(case["id"],flush=True)
    for name,rows in batches.items():
        output={"schema":"hal-quality-run/1","kind":"inference","fixture_sha256":hashlib.sha256(blob).hexdigest(),
                "checkpoint":{"id":BASE_ID,"revision":BASE_REV,"base_safetensors_sha256":sha(a.base/"model.safetensors"),
                              "adapter_sha256":sha(a.adapter/"adapter_model.safetensors") if name=="adapter" else None},
                "runtime":{"engine":"torch-transformers","device":"CPU","torch":torch.__version__,"threads":a.threads,
                           "dtype":"fp32","max_new_tokens":32,"greedy":True},"results":rows}
        write(a.out/(name+".json"),output)


if __name__=="__main__":
    main()
