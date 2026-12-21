"""CPU-friendly EXP pilot. Generated programs are evaluated only in an isolated container."""
import argparse, json, random, subprocess, tempfile, pathlib, sys, hashlib
import ast
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def task(seed):
    r=random.Random(seed)
    k=r.randint(2,19)
    op=r.choice(["sum","count","max","min","first","last"])
    prompt=f"Write only Python code defining solve(xs), returning the {op} of integers divisible by {k}. For empty matches return 0."
    cases=[]
    for xs in [[],[0],[-k,-2*k],[k,k,1]]+[[r.randint(-100,100) for _ in range(r.randrange(20))] for _ in range(12)]:
        ys=[x for x in xs if x%k==0]
        y={"sum":lambda:sum(ys),"count":lambda:len(ys),"max":lambda:max(ys,default=0),"min":lambda:min(ys,default=0),"first":lambda:ys[0] if ys else 0,"last":lambda:ys[-1] if ys else 0}[op]()
        cases.append((xs,y))
    return prompt,cases,op,k

def teacher(op,k):
    expr={"sum":"sum(ys)","count":"len(ys)","max":"max(ys, default=0)","min":"min(ys, default=0)","first":"ys[0] if ys else 0","last":"ys[-1] if ys else 0"}[op]
    return f"def solve(xs):\n    ys = [x for x in xs if x % {k} == 0]\n    return {expr}"

def evaluate(code,cases):
    try:
        tree=ast.parse(code)
        if any(isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)) or isinstance(n,ast.Name) and n.id.startswith("_") or isinstance(n,ast.Attribute) and n.attr.startswith("_") or isinstance(n,ast.Name) and n.id in {"exec","eval","open","compile","exit","quit","print","getattr","setattr","globals","locals","vars","input"} for n in ast.walk(tree)):
            return False,"Unsupported operation"
    except SyntaxError as e:
        return False,str(e)
    # No host execution: Docker has no network, no host mounts, limited resources.
    script=code+"\n"+ "\n".join(f"print(repr(solve({x!r})))" for x,y in cases)
    try:
        p=subprocess.run(["docker","run","--rm","-i","--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges","--memory=64m","--cpus=.5","--pids-limit=16","--user=65534:65534","python:3.11-alpine","python","-I","-B","-"],input=script,text=True,capture_output=True,timeout=20)
        ok=p.returncode==0 and p.stdout.splitlines()==[repr(y) for _,y in cases]
        return ok, "" if ok else p.stderr[-500:] or "Output mismatch"
    except subprocess.TimeoutExpired:
        return False,"Execution timeout"

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    a.add_argument("--episodes",type=int,default=48)
    a.add_argument("--tests",type=int,default=48)
    a.add_argument("--out",default="exp-output")
    args=a.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    out=pathlib.Path(args.out);out.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-6)
    def generate(q,feedback=""):
        model.eval()
        messages=[{"role":"user","content":q+feedback}]
        ids=tok.apply_chat_template(messages,add_generation_prompt=True,return_tensors="pt")
        with torch.no_grad():
            result=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=160,do_sample=False,pad_token_id=tok.eos_token_id)
        code=tok.decode(result[0,ids.shape[1]:],skip_special_tokens=True).strip()
        if "```" in code:
            code=code.split("```")[1].removeprefix("python").strip()
        return code
    def bench():
        return [int(evaluate(generate(q),c)[0]) for q,c,_,_ in map(task,range(10000,10000+args.tests))]
    def digest():
        return hashlib.sha256(next(model.parameters()).detach().cpu().numpy().tobytes()).hexdigest()
    before=bench(); initial=digest(); replay=[]; updates=0; first_pass=0; recovered=0; attempts=0; assisted=0
    with (out/"episodes.jsonl").open("w") as log:
        for seed in range(args.episodes):
            q,c,op,k=task(seed); feedback=""
            for attempt in range(3):
                code=generate(q,feedback)
                attempts+=1
                ok,error=evaluate(code,c)
                log.write(json.dumps(dict(seed=seed,attempt=attempt,prompt=q,code=code,passed=ok,error=error))+"\n");log.flush()
                if ok:
                    replay.append((q,code));first_pass+=int(attempt==0);recovered+=int(attempt>0);break
                feedback="\nPrevious attempt:\n"+code[:1200]+"\nCorrect the implementation. Error: "+error
            if not ok:
                answer=teacher(op,k)
                verified,_=evaluate(answer,c)
                if verified:
                    replay.append((q,answer));assisted+=1
            if len(replay)>=12 and (seed+1)%12==0:
                model.train()
                for prompt,answer in random.Random(seed).sample(replay,min(12,len(replay))):
                    prefix=tok.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,return_tensors="pt")
                    tail=tok(answer+tok.eos_token,add_special_tokens=False,return_tensors="pt").input_ids
                    ids=torch.cat([prefix,tail],dim=1)
                    labels=ids.clone();labels[:,:prefix.shape[1]]=-100
                    opt.zero_grad();model(ids,labels=labels).loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();updates+=1
    after=bench()
    report=dict(baseline_pass=sum(before),trained_pass=sum(after),test_count=args.tests,improved=sum(b<a for b,a in zip(before,after)),regressed=sum(b>a for b,a in zip(before,after)),first_pass=first_pass,recovered=recovered,attempts=attempts,updates=updates,weight_hash_before=initial,weight_hash_after=digest(),accepted_experiences=len(replay),teacher_assisted=assisted,release_eligible=sum(after)>sum(before) and not any(b>a for b,a in zip(before,after)))
    (out/"report.json").write_text(json.dumps(report,indent=2))
    model.save_pretrained(out/"candidate");tok.save_pretrained(out/"candidate")
    print(report)
if __name__=="__main__": main()
