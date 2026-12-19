import json, subprocess, time, os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(2)
base=os.environ.get("HAL_MODEL","Qwen/Qwen2.5-Coder-0.5B-Instruct")
tok=AutoTokenizer.from_pretrained(base)
model=AutoModelForCausalLM.from_pretrained(base).eval()
cases=[
("correctness","Implement JS function mergeIntervals(a) merging overlapping closed intervals without mutation.","JSON.stringify(mergeIntervals([[5,7],[1,3],[2,6]]))==='[[1,7]]'&&mergeIntervals([]).length===0"),
("correctness","Implement JS function groupBy(a,key) returning a Map from property values to arrays.","groupBy([{x:1},{x:2},{x:1}],'x').get(1).length===2"),
("correctness","Implement JS function transpose(a) transposing a rectangular matrix.","JSON.stringify(transpose([[1,2,3],[4,5,6]]))==='[[1,4],[2,5],[3,6]]'"),
("edges","Implement JS function median(a) returning null for empty input, without mutating input.","(()=>{let a=[10,2,4,8];return median(a)===6&&median([])===null&&a[0]===10})()"),
("edges","Implement JS function divide(a,b) returning null for zero divisor or nonfinite inputs.","divide(4,2)===2&&divide(1,0)===null&&divide(Infinity,2)===null"),
("algorithm","Implement JS function shortest(g,s,t) returning shortest unweighted path length in adjacency-list object or -1.","shortest({a:['b','c'],b:['a','d'],c:['a'],d:[]},'a','d')===2&&shortest({a:[]},'a','z')===-1"),
("algorithm","Implement JS function longestUnique(s) returning length of longest substring without repeated characters.","longestUnique('abba')===2&&longestUnique('abcabcbb')===3&&longestUnique('')===0"),
("security","Implement JS function safeGet(o,k) returning own property value only, undefined otherwise.","safeGet({x:3},'x')===3&&safeGet({},'constructor')===undefined&&safeGet(Object.create({x:1}),'x')===undefined"),
("security","Implement JS function escapeText(s) escaping HTML ampersand, less than, greater than, double and single quotes using standard entities (single quote &#39;).","escapeText('<&>\\\"\\\'')==='&lt;&amp;&gt;&quot;&#39;'"),
("repair","Fix function search(a,x){let l=0,r=a.length;while(l<r){let m=(l+r)>>1;if(a[m]<x)l=m;else r=m;}return l;} to return first index >= x, or length.","search([1,3,3,5],3)===1&&search([1,3],4)===2&&search([],1)===0"),
("efficiency","Implement JS function duplicates(a) returning distinct repeated values in order of second occurrence, in O(n) expected time.","JSON.stringify(duplicates([3,1,1,3,3]))==='[1,3]'&&duplicates(Array.from({length:50000},(_,i)=>i)).length===0")
]
runner="""const vm=require('node:vm'),fs=require('node:fs');const d=JSON.parse(fs.readFileSync(0,'utf8'));try{const c=vm.createContext(Object.create(null),{codeGeneration:{strings:false,wasm:false}});vm.runInContext(d.code,c,{timeout:500});process.exit(vm.runInContext(d.test,c,{timeout:500})===true?0:1)}catch(e){console.error(String(e));process.exit(1)}"""
results=[]
for category,q,test in cases:
    p=tok.apply_chat_template([{"role":"user","content":q+" Return only JavaScript code."}],add_generation_prompt=True,return_tensors="pt")
    start=time.monotonic()
    with torch.no_grad(): raw=tok.decode(model.generate(p,attention_mask=torch.ones_like(p),max_new_tokens=384,do_sample=False,pad_token_id=tok.eos_token_id)[0,p.shape[1]:],skip_special_tokens=True).strip()
    code=raw.split("\n",1)[-1].split("```")[0] if raw.startswith("```") else raw
    try:
        run=subprocess.run(["docker","run","--rm","-i","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--memory=128m","--pids-limit=32","--user=65534:65534","node:22-alpine","node","--max-old-space-size=64","-e",runner],input=json.dumps(dict(code=code,test=test)),text=True,capture_output=True,timeout=15)
        passed=run.returncode==0;error=run.stderr[-500:]
    except subprocess.TimeoutExpired:passed=False;error="timeout"
    row=dict(category=category,prompt=q,code=raw,passed=passed,error=error,seconds=round(time.monotonic()-start,2));results.append(row);print(json.dumps(row),flush=True)
weights=dict(correctness=30,edges=20,algorithm=15,security=15,repair=10,efficiency=10)
score=sum(w*sum(x["passed"] for x in results if x["category"]==k)/sum(x["category"]==k for x in results) for k,w in weights.items())
report=dict(model=base,revision=getattr(model.config,"_commit_hash",None),score=score,passed=sum(x["passed"] for x in results),total=len(results),gate=score>=95 and all(x["passed"] for x in results if x["category"]=="security"),results=results)
Path("critical-report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
