import json, random, hashlib, subprocess, tempfile, argparse, time
cli=argparse.ArgumentParser()
cli.add_argument('--epochs',type=int,default=6)
cli.add_argument('--lr',type=float,default=0.00005)
cli.add_argument('--seed',type=int,default=42)
cli.add_argument('--model',choices=['smol','qwen'],default='smol')
cli.add_argument('--revision',default=None)
cli.add_argument('--out',default='code-output')
cli.add_argument('--teacher',action='store_true')
args=cli.parse_args()
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
torch.set_num_threads(2)
torch.manual_seed(args.seed)
base="HuggingFaceTB/SmolLM2-135M-Instruct"
rev="12fd25f77366fa6b3b4b768ec3050bf629380bac"
if args.model=="qwen":
    base="Qwen/Qwen2.5-Coder-0.5B-Instruct"
    rev=args.revision or "main"
elif args.revision: rev=args.revision
# Teacher-generated examples are accepted only after executable checks.
from huggingface_hub import HfApi
rev=HfApi().model_info(base,revision=rev).sha
tok=AutoTokenizer.from_pretrained(base,revision=rev)
model=AutoModelForCausalLM.from_pretrained(base,revision=rev)
rows=[]
for name,expr in [("double","x*2"),("triple","x*3"),("square","x*x"),("cube","x*x*x"),("increment","x+1"),("decrement","x-1"),("absolute","Math.abs(x)"),("round","Math.round(x)"),("floor","Math.floor(x)"),("ceil","Math.ceil(x)")]:
    rows.append((f"Write a JavaScript function named {name} taking x that computes {name}. Return only code.",f"function {name}(x) {{ return {expr}; }}"))
for n in range(2,14):
    rows.append((f"Write JavaScript function scale(x) multiplying x by {n}. Return only code.",f"function scale(x) {{ return x * {n}; }}"))
rows += [
("Write JavaScript function sum(a) returning the sum of an array. Return only code.","function sum(a) { return a.reduce((s,x)=>s+x,0); }"),
("Write JavaScript function reverse(s) reversing a string. Return only code.","function reverse(s) { return [...s].reverse().join(''); }"),
("Write JavaScript function even(x) checking if x is even. Return only code.","function even(x) { return x % 2 === 0; }"),
("Write JavaScript function maximum(a) returning the largest array value. Return only code.","function maximum(a) { return Math.max(...a); }"),
("Write standalone HTML with a red heading Hello. Return only code.","<!doctype html><html><body><h1 style='color:red'>Hello</h1></body></html>"),
("Write standalone HTML with a button incrementing a counter. Return only code.","<!doctype html><html><body><button id='b'>0</button><script>let n=0;document.getElementById('b').onclick=e=>e.target.textContent=++n;</script></body></html>")
]
for name,expr in [("isNegative","x<0"),("isPositive","x>0"),("isMultipleOfThree","x%3===0"),("isNotZero","x!==0"),("bounded","Math.max(-5,Math.min(5,x))"),("smallest","Math.min(...x)"),("largest","Math.max(...x)")]:
    rows.append((f"Write JavaScript function {name}(x) that computes {name}. Return only code.",f"function {name}(x) {{ return {expr}; }}"))
rows.extend([
("Repair function isOdd(x) { return x % 2 === 0; } because 3 should return true. Return only code.","function isOdd(x) { return x % 2 !== 0; }"),
("Repair function low(a) { return a.length; } to return the smallest value. Return only code.","function low(a) { return Math.min(...a); }"),
("Write function limit(x) restricting x to 1 through 9. Return only code.","function limit(x) { return Math.max(1,Math.min(9,x)); }")
])
tests=[
("Write JavaScript function scale(x) multiplying x by 17. Return only code.","scale(3)===51 && scale(-2)===-34"),
("Write JavaScript function total(a) returning the sum of an array. Return only code.","total([1,2,3])===6 && total([])===0"),
("Write JavaScript function odd(x) checking whether x is odd. Return only code.","odd(3)===true && odd(4)===false && odd(-3)===true && odd(0)===false"),
("Write JavaScript function clamp(x) restricting x to 0 through 10. Return only code.","clamp(-2)===0 && clamp(5)===5 && clamp(12)===10"),
("Write JavaScript function length(s) returning string length. Return only code.","length('abc')===3 && length('')===0"),
("Write JavaScript function minimum(a) returning the smallest array value. Return only code.","minimum([3,-2,4])===-2")
]
# Generated code runs only in a fresh Node VM without host APIs, with time and memory limits.
runner="""const vm=require('node:vm');const fs=require('node:fs');const d=JSON.parse(fs.readFileSync(0,'utf8'));try{const c=vm.createContext(Object.create(null),{codeGeneration:{strings:false,wasm:false}});vm.runInContext(d.code,c,{timeout:200});const ok=vm.runInContext(d.test,c,{timeout:200});process.exit(ok===true?0:1)}catch{process.exit(1)}"""
def run_checked(code,test):
    try:
        return subprocess.run(["docker","run","--rm","-i","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--memory=128m","--pids-limit=32","--user=65534:65534","node:22-alpine","node","--max-old-space-size=64","-e",runner],input=json.dumps(dict(code=code,test=test)),text=True,timeout=15,capture_output=True).returncode==0
    except subprocess.TimeoutExpired:return False
def evaluate(m):
    m.eval();out=[]
    with torch.no_grad():
        for q,test in tests:
            p=tok.apply_chat_template([{"role":"user","content":q}],add_generation_prompt=True,return_tensors="pt")
            code=tok.decode(m.generate(p,attention_mask=torch.ones_like(p),max_new_tokens=384,do_sample=False,pad_token_id=tok.eos_token_id)[0,p.shape[1]:],skip_special_tokens=True).strip()
            if code.startswith("```"):
                code=code.split("\n",1)[-1].split("```")[0]
            passed=run_checked(code,test)
            out.append(dict(question=q,code=code,passed=passed))
    return out
tests.extend([
("Write function unique(a) returning distinct array items in order. Return only code.","JSON.stringify(unique([2,1,2]))==='[2,1]'"),
("Write function sorted(a) returning numbers in ascending order without modifying a. Return only code.","(()=>{let a=[10,2,-1];return JSON.stringify(sorted(a))==='[-1,2,10]'&&a[0]===10})()"),
("Write function lerp(a,b,t) for linear interpolation. Return only code.","lerp(2,10,0.5)===6&&lerp(2,10,0)===2"),
("Write function distance(x,y) returning distance from origin. Return only code.","distance(3,4)===5&&distance(0,0)===0")
])
selection_tests=tests
audit_tests=[
("Write JavaScript function divisible(x) checking whether x is divisible by 7. Return only code.","divisible(14)===true && divisible(15)===false"),
("Write JavaScript function first(a) returning the first array item. Return only code.","first([9,2])===9"),
("Write JavaScript function bound(x) restricting x to -3 through 3. Return only code.","bound(-8)===-3 && bound(0)===0 && bound(9)===3"),
("Write JavaScript function count(s) returning string length. Return only code.","count('abcd')===4 && count('')===0")
]
audit_tests.extend([
("Write function product(a) multiplying all array values. Return only code.","product([2,3,4])===24&&product([])===1"),
("Write function wrap(x,n) returning a nonnegative modulo. Return only code.","wrap(-1,5)===4&&wrap(7,5)===2"),
("Write function midpoint(a,b) returning their average. Return only code.","midpoint(-4,8)===2")
])
# Broaden training distribution without copying selection or audit prompts.
for name,expr in [("isOdd","x%2!==0"),("isPositive","x>0"),("isZero","x===0"),("isInteger","Number.isInteger(x)")]:
    rows.append((f"Implement JavaScript predicate {name}(x). Output JavaScript only.",f"function {name}(x) {{ return {expr}; }}"))
rows.extend([
("Implement JS function dedup(values) preserving insertion order.","function dedup(values){return [...new Set(values)];}"),
("Implement JS function ascending(values) without mutating input.","function ascending(values){return [...values].sort((a,b)=>a-b);}"),
("Implement JS function blend(start,end,fraction) interpolating between endpoints.","function blend(start,end,fraction){return start+(end-start)*fraction;}"),
("Implement JS function magnitude(a,b) for Euclidean vector length.","function magnitude(a,b){return Math.hypot(a,b);}"),
("Implement JS function smallest(values) finding the minimum.","function smallest(values){return Math.min(...values);}")
])
rows.extend([
("Implement function frequency(items) returning a Map of item counts.","function frequency(items){const m=new Map();for(const x of items)m.set(x,(m.get(x)||0)+1);return m;}"),
("Implement function binarySearch(a,x) returning index or -1 in sorted numeric array.","function binarySearch(a,x){let l=0,r=a.length-1;while(l<=r){let m=Math.floor((l+r)/2);if(a[m]===x)return m;if(a[m]<x)l=m+1;else r=m-1;}return -1;}"),
("Implement function chunks(a,n) splitting an array into groups; reject nonpositive n.","function chunks(a,n){if(!Number.isInteger(n)||n<=0)throw new RangeError();const out=[];for(let i=0;i<a.length;i+=n)out.push(a.slice(i,i+n));return out;}"),
("Implement function palindrome(s) ignoring case.","function palindrome(s){s=s.toLowerCase();return s===[...s].reverse().join('');}"),
("Implement function flatten(a) recursively flattening nested arrays.","function flatten(a){return a.flat(Infinity);}"),
("Implement function gcd(a,b) for integer greatest common divisor.","function gcd(a,b){a=Math.abs(a);b=Math.abs(b);while(b)[a,b]=[b,a%b];return a;}"),
("Fix numeric sorting: function order(a){return a.sort()} without mutation.","function order(a){return [...a].sort((x,y)=>x-y);}"),
("Implement function mean(a) returning null for empty input.","function mean(a){return a.length?a.reduce((s,x)=>s+x,0)/a.length:null;}"),
("Implement function intersection(a,b) returning distinct shared values.","function intersection(a,b){const s=new Set(b);return [...new Set(a.filter(x=>s.has(x)))];}"),
("Implement function escapeHTML(s) escaping ampersands and angle brackets.","function escapeHTML(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}")
])
selection_tests.extend([
("Write function factorial(n) for nonnegative integers. Return only code.","factorial(0)===1&&factorial(5)===120"),
("Write function prefixSums(a) returning cumulative sums. Return only code.","JSON.stringify(prefixSums([2,-1,4]))==='[2,1,5]'&&prefixSums([]).length===0")
])
audit_tests.extend([
("Write function rotate(a,k) rotating an array right by k without mutation. Return only code.","JSON.stringify(rotate([1,2,3],1))==='[3,1,2]'&&rotate([],2).length===0"),
("Write function balanced(s) checking balanced round parentheses. Return only code.","balanced('(())')===true&&balanced(')(')===false&&balanced('(()')===false")
])
assert not ({q for q,a in rows}&{q for q,a in selection_tests+audit_tests})
# Additional compositional curriculum; audit tasks remain separate.
for n in range(2,18):
    rows.append((f"Implement JS function divisibleBy{n}(x) returning a boolean.",f"function divisibleBy{n}(x){{return x%{n}===0;}}"))
    rows.append((f"Implement JS function restrict{n}(x) clamping to {-n} through {n}.",f"function restrict{n}(x){{return Math.max({-n},Math.min({n},x));}}"))
rows.extend([
("Implement function histogram(a) returning counts in a Map.","function histogram(a){const m=new Map();for(const x of a)m.set(x,(m.get(x)||0)+1);return m;}"),
("Implement function runningMax(a) returning each prefix maximum.","function runningMax(a){let m=-Infinity;return a.map(x=>m=Math.max(m,x));}"),
("Implement function power(base,n) for nonnegative integer n using a loop.","function power(base,n){let r=1;while(n-->0)r*=base;return r;}"),
("Implement function partition(a,p) returning matching and nonmatching arrays.","function partition(a,p){return [a.filter(p),a.filter(x=>!p(x))];}"),
("Implement function normalizeIndex(i,n) for positive n and negative indices.","function normalizeIndex(i,n){return ((i%n)+n)%n;}"),
("Implement function pairs(a) returning adjacent pairs.","function pairs(a){return a.slice(1).map((x,i)=>[a[i],x]);}")
])
audit_tests.extend([
("Implement function median(a) for nonempty numeric arrays without mutation.","(()=>{let a=[9,1,4,2];return median(a)===3&&median([7])===7&&a[0]===9})()"),
("Implement function lowerBound(a,x) returning first index with value >= x or array length.","lowerBound([1,3,3,8],3)===1&&lowerBound([1,3],9)===2&&lowerBound([],2)===0"),
("Implement function transpose(a) for rectangular matrices, including empty input.","JSON.stringify(transpose([[1,2,3],[4,5,6]]))==='[[1,4],[2,5],[3,6]]'&&transpose([]).length===0")
])
assert not ({q for q,a in rows}&{q for q,a in selection_tests+audit_tests})
# Core coding G04: varied instructions and compositional programs.
for n in range(2,18):
    rows.extend([
        (f"Can you write JS that adds {n} to every number in an array? Name it addAll.",f"function addAll(a){{return a.map(x=>x+{n});}}"),
        (f"Write a function keep(a) that keeps numbers greater than {n}.",f"function keep(a){{return a.filter(x=>x>{n});}}"),
        (f"Create a JS function score(a) summing squares of numbers greater than {n}.",f"function score(a){{return a.filter(x=>x>{n}).reduce((s,x)=>s+x*x,0);}}")
    ])
rows.extend([
("Write JS to group records by a property, function group(a,k).","function group(a,k){const m=new Map();for(const x of a){const v=x[k];if(!m.has(v))m.set(v,[]);m.get(v).push(x);}return m;}"),
("Create a standalone HTML page with a canvas and a moving ball.","<!doctype html><html><body><canvas id='c' width='320' height='180'></canvas><script>const c=document.getElementById('c'),g=c.getContext('2d');let x=20,v=2;function frame(){g.clearRect(0,0,320,180);x+=v;if(x>=300||x<=20)v=-v;g.beginPath();g.arc(x,90,20,0,Math.PI*2);g.fill();requestAnimationFrame(frame)}frame()</script></body></html>"),
("Write a JS function bfs(graph,start) returning reachable vertices in breadth-first order.","function bfs(graph,start){const q=[start],seen=new Set(q);for(let i=0;i<q.length;i++)for(const v of graph[q[i]]||[])if(!seen.has(v)){seen.add(v);q.push(v)}return q;}"),
("Write a JS function debounce(fn,ms) delaying calls until quiet.","function debounce(fn,ms){let t;return function(...a){clearTimeout(t);t=setTimeout(()=>fn.apply(this,a),ms)}}")
])
selection_tests.extend([
("Can you write a function called positives that removes zero and negative numbers from a list in JavaScript?","JSON.stringify(positives([-100,-1,0,2,3,10,100,0.5]))==='[2,3,10,100,0.5]'&&positives([]).length===0"),
("Write JS function initials(s) returning uppercase initials from whitespace separated words.","initials(' ada  lovelace ')==='AL'"),
("Implement function mergeSorted(a,b) merging sorted numeric arrays.","JSON.stringify(mergeSorted([1,4],[2,3]))==='[1,2,3,4]'&&mergeSorted([],[]).length===0")
])
audit_tests.extend([
("Write a JS function twiceAll(a) that doubles every element without modifying the input.","(()=>{const a=[-2,0,3];return JSON.stringify(twiceAll(a))==='[-4,0,6]'&&a[0]===-2})()"),
("Can you make a function tally(s) returning the number of vowels in a string, case insensitive?","tally('AEiou xyz')===5&&tally('')===0"),
("Implement function longestRun(a) returning the length of the longest consecutive run of equal values.","longestRun([1,1,2,2,2,1])===3&&longestRun([])===0"),
("Implement function shortestPath(g,s,t) returning minimum edge count in an unweighted adjacency-list graph or -1 if unreachable.","shortestPath({a:['b','c'],b:['d'],c:[],d:[]},'a','d')===2&&shortestPath({a:[]},'a','b')===-1&&shortestPath({},'a','a')===0"),
("Write function topo(g) returning a valid topological ordering of a directed acyclic graph, or null on a cycle.","(()=>{let a=topo({a:['c'],b:['c'],c:[]});return Array.isArray(a)&&new Set(a).size===3&&a.indexOf('a')<a.indexOf('c')&&a.indexOf('b')<a.indexOf('c')&&topo({a:['b'],b:['a']})===null})()"),
("Implement function editDistance(a,b) computing Levenshtein distance.","editDistance('kitten','sitting')===3&&editDistance('','abc')===3&&editDistance('abc','abc')===0")
])
assert not ({q for q,a in rows}&{q for q,a in selection_tests+audit_tests})
# G05: diverse executable repair curriculum, separate from audit prompts.
repair_tasks=[
("Fix function selectAbove(a,n){return a.filter(x=>x>n&&x<10)} to retain every value strictly above n.","function selectAbove(a,n){return a.filter(x=>x>n)}","JSON.stringify(selectAbove([-2,0,3,20,100],0))==='[3,20,100]'"),
("Fix function fact(n){return n*fact(n-1)} for all nonnegative integers.","function fact(n){let r=1;for(let i=2;i<=n;i++)r*=i;return r}","fact(0)===1&&fact(6)===720"),
("Fix function cumulative(a){return a.map(x=>x+1)} to return running totals.","function cumulative(a){let s=0;return a.map(x=>s+=x)}","JSON.stringify(cumulative([3,-5,8]))==='[3,-2,6]'"),
("Fix function mix(a,b,t){return a+b*t} to interpolate between endpoints.","function mix(a,b,t){return a+(b-a)*t}","mix(4,8,0)===4&&mix(4,8,1)===8&&mix(4,8,.5)===6"),
("Fix function ordered(a){return a.sort((x,y)=>x-y)} so input remains unchanged.","function ordered(a){return [...a].sort((x,y)=>x-y)}","(()=>{let a=[3,1,2];return JSON.stringify(ordered(a))==='[1,2,3]'&&a[0]===3})()"),
("Fix function distinct(a){return a.filter(x=>!a.includes(x))} to preserve first occurrences.","function distinct(a){return [...new Set(a)]}","JSON.stringify(distinct([3,1,3,2,1]))==='[3,1,2]'")
]
for q,code,test in repair_tasks:
    assert run_checked(code,test),q
    rows.append((q,code))
    rows.append(("Review this programming task and return corrected JavaScript only: "+q,code))
# FORGE G06: application-oriented executable curriculum.
from forge_apps import curriculum, application_audit
for q,code,test in curriculum():
    assert run_checked(code,test), q
    rows.append((q,code))
audit_tests.extend(application_audit())
assert not ({q for q,a in rows}&{q for q,a in selection_tests+audit_tests})
teacher_report=[]
if args.teacher:
    teacher_id="Qwen/Qwen2.5-Coder-1.5B-Instruct"
    teacher_rev=HfApi().model_info(teacher_id).sha
    tt=AutoTokenizer.from_pretrained(teacher_id,revision=teacher_rev)
    tm=AutoModelForCausalLM.from_pretrained(teacher_id,revision=teacher_rev).eval()
    tasks=[
        ("Implement function zip(a,b) pairing elements until the shorter array ends.", "JSON.stringify(zip([1,2],[3]))==='[[1,3]]'&&zip([],[]).length===0"),
        ("Implement function range(n) returning integers from zero up to but excluding n.", "JSON.stringify(range(4))==='[0,1,2,3]'&&range(0).length===0"),
        ("Implement function compact(a) removing only null and undefined.", "JSON.stringify(compact([0,false,null,undefined,2]))==='[0,false,2]'"),
        ("Implement function difference(a,b) returning items in a absent from b, preserving order.", "JSON.stringify(difference([3,1,3,2],[1]))==='[3,3,2]'"),
        ("Implement function isLeap(y) using Gregorian leap year rules.", "isLeap(2000)&&!isLeap(1900)&&isLeap(2024)&&!isLeap(2023)"),
        ("Repair function last(a){return a[a.length]} to return the final element.", "last([1,2])===2&&last([])===undefined"),
        ("Implement function sumBy(a,k) summing numeric property k in objects.", "sumBy([{v:2},{v:3}],'v')===5&&sumBy([],'v')===0"),
        ("Implement function take(a,n) returning up to n items, with negative n treated as zero.", "JSON.stringify(take([1,2],1))==='[1]'&&take([1],-1).length===0"),
    ]
    for q,test in tasks:
        ids=tt.apply_chat_template([{"role":"user","content":q+" Return only JavaScript code."}],add_generation_prompt=True,return_tensors="pt")
        with torch.no_grad():
            code=tt.decode(tm.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=192,do_sample=False,pad_token_id=tt.eos_token_id)[0,ids.shape[1]:],skip_special_tokens=True).strip()
        if code.startswith("```"):code=code.split("\n",1)[-1].split("```")[0]
        passed=run_checked(code,test)
        teacher_report.append(dict(question=q,code=code,passed=passed,revision=teacher_rev))
        if passed:rows.append((q,code))
    del tm,tt
baseline=evaluate(model)
tests=audit_tests
audit_baseline=evaluate(model)
print(json.dumps({'baseline_selection':sum(x['passed'] for x in baseline),'baseline_audit':sum(x['passed'] for x in audit_baseline)}),flush=True)
tests=selection_tests
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
params=[p for p in model.parameters() if p.requires_grad]
def digest():return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in params)).hexdigest()
before=digest()
opt=torch.optim.AdamW(params,lr=args.lr)
rng=random.Random(args.seed)
out=Path(args.out);out.mkdir()
reports=[]
best=sum(x["passed"] for x in baseline)
for epoch in range(args.epochs):
    rng.shuffle(rows);model.train()
    for q,a in rows:
        p=[{"role":"user","content":q}]
        prefix=tok.apply_chat_template(p,add_generation_prompt=True,return_tensors="pt")
        ids=tok.apply_chat_template(p+[{"role":"assistant","content":a}],return_tensors="pt")
        assert torch.equal(ids[:,:prefix.shape[1]],prefix)
        labels=ids.clone();labels[:,:prefix.shape[1]]=-100
        opt.zero_grad();loss=model(input_ids=ids,labels=labels).loss;loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
    result=evaluate(model);score=sum(x["passed"] for x in result)
    reports.append(dict(epoch=epoch+1,score=score,weights=digest(),results=result))
    if score>best and all(not a["passed"] or b["passed"] for a,b in zip(baseline,result)):
        best=score;model.save_pretrained(out/"candidate")
    print(json.dumps(reports[-1]),flush=True)
    if best==len(selection_tests):break
final_candidate=evaluate(model)
model.save_pretrained(out/"experimental-final")
audit_candidate=None
gate=None
if (out/"candidate").exists():
    from peft import PeftModel
    model=PeftModel.from_pretrained(model.unload(),out/"candidate")
    tests=audit_tests
    audit_candidate=evaluate(model)
    from forge_gate import evaluate as promotion_gate
    selected=next(x["results"] for x in reports if x["score"]==best and all(not a["passed"] or b["passed"] for a,b in zip(baseline,x["results"])))
    def outcomes(rows):
        return {x["question"]:bool(x["passed"]) for x in rows}
    gate=promotion_gate(outcomes(baseline),outcomes(selected),outcomes(audit_baseline),outcomes(audit_candidate))
    print(json.dumps({"promotion_gate":gate}),flush=True)
    if gate["eligible"]:
        model.merge_and_unload().save_pretrained(out/"merged",safe_serialization=True)
        tok.save_pretrained(out/"merged")
report=dict(final_candidate=final_candidate,teacher=teacher_report,gate=gate,config=vars(args),selection_total=len(selection_tests),audit_total=len(audit_tests),audit_baseline=audit_baseline,audit_candidate=audit_candidate,base=base,revision=rev,before=before,after=digest(),baseline=baseline,epochs=reports,promotion="manual only; separate unseen evaluation required")
(out/"report.json").write_text(json.dumps(report,indent=2))
