"""Independent JavaScript evaluation; no training or checkpoint selection."""
import argparse,json,random,hashlib,subprocess
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel
p=argparse.ArgumentParser()
p.add_argument("--adapter")
p.add_argument("--seed",type=int,default=2027)
p.add_argument("--out",default="generalization.json")
args=p.parse_args()
torch.set_num_threads(2)
rng=random.Random(args.seed)
base="HuggingFaceTB/SmolLM2-135M-Instruct"
rev="12fd25f77366fa6b3b4b768ec3050bf629380bac"
tok=AutoTokenizer.from_pretrained(base,revision=rev)
model=AutoModelForCausalLM.from_pretrained(base,revision=rev).eval()
cases=[]
def add(level,q,name,inputs,expected):
    cases.append(dict(level=level,prompt=q,name=name,inputs=inputs,expected=expected))
arrays=[[rng.randint(-100,100) for _ in range(rng.randrange(0,20))] for _ in range(24)]
add("simple","Write JavaScript function negatives(a) returning only negative numbers.","negatives",[[a] for a in arrays],[[x for x in a if x<0] for a in arrays])
add("simple","Write JavaScript function countZero(a) counting zero values.","countZero",[[a] for a in arrays+[[0,0,1],[]]],[a.count(0) for a in arrays+[[0,0,1],[]]])
add("simple","Write JavaScript function span(a) returning max minus min, or zero for empty input.","span",[[a] for a in arrays],[max(a)-min(a) if a else 0 for a in arrays])
add("intermediate","Write JavaScript function adjacentDiff(a) returning each element minus its predecessor, omitting the first element.","adjacentDiff",[[a] for a in arrays],[[y-x for x,y in zip(a,a[1:])] for a in arrays])
add("intermediate","Write JavaScript function movingSum(a,k) returning sums of every contiguous window of positive size k.","movingSum",[[a,3] for a in arrays],[ [sum(a[i:i+3]) for i in range(len(a)-2)] for a in arrays])
add("intermediate","Write JavaScript function runs(a) returning arrays of consecutive equal values.","runs",[[a] for a in [[1,1,2,1],[],[0,0,0],[1,2,3]]],[[[1,1],[2],[1]],[],[[0,0,0]],[[1],[2],[3]]])
add("advanced","Write JavaScript function maxSubarray(a) returning maximum contiguous subarray sum, allowing empty subarray.","maxSubarray",[[a] for a in arrays],[max([0]+[sum(a[i:j]) for i in range(len(a)) for j in range(i+1,len(a)+1)]) for a in arrays])
add("advanced","Write JavaScript function inversions(a) counting pairs i<j with a[i]>a[j].","inversions",[[a] for a in arrays],[sum(x>y for i,x in enumerate(a) for y in a[i+1:]) for a in arrays])
runner="""const vm=require('node:vm'),fs=require('node:fs');const d=JSON.parse(fs.readFileSync(0,'utf8'));try{const c=vm.createContext(Object.create(null),{codeGeneration:{strings:false,wasm:false}});vm.runInContext(d.code,c,{timeout:200});const actual=vm.runInContext(d.name+'(...'+JSON.stringify(d.input)+')',c,{timeout:200});process.exit(JSON.stringify(actual)===JSON.stringify(d.expected)?0:1)}catch{process.exit(1)}"""
def evaluate(m):
    results=[]
    for c in cases:
        ids=tok.apply_chat_template([{"role":"user","content":c["prompt"]+" Return only code."}],add_generation_prompt=True,return_tensors="pt")
        with torch.inference_mode():
            code=tok.decode(m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=384,do_sample=False,pad_token_id=tok.eos_token_id)[0,ids.shape[1]:],skip_special_tokens=True).strip()
        if code.startswith("```"):code=code.split("\n",1)[-1].split("```")[0]
        checks=[]
        for x,y in zip(c["inputs"],c["expected"]):
            try:
                rc=subprocess.run(["docker","run","--rm","-i","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--memory=128m","--pids-limit=32","--user=65534:65534","node:22-alpine","node","--max-old-space-size=64","-e",runner],input=json.dumps(dict(code=code,name=c["name"],input=x,expected=y)),text=True,capture_output=True,timeout=15).returncode
                checks.append(rc==0)
            except subprocess.TimeoutExpired:checks.append(False)
        row=dict(prompt=c["prompt"],level=c["level"],code=code,passed=all(checks),checks_passed=sum(checks),checks_total=len(checks))
        results.append(row)
        print(json.dumps(row),flush=True)
    return results
report=dict(base=base,revision=rev,seed=args.seed,dataset_sha256=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),baseline=evaluate(model))
if args.adapter:report["candidate"]=evaluate(PeftModel.from_pretrained(model,args.adapter).eval())
Path(args.out).write_text(json.dumps(report,indent=2))
