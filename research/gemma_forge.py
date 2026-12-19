import json, random, hashlib, os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
torch.set_num_threads(2)
torch.manual_seed(42)
base=os.environ.get("HAL_BASE","HuggingFaceTB/SmolLM2-135M-Instruct")
rev=os.environ.get("HAL_REV","12fd25f77366fa6b3b4b768ec3050bf629380bac")
tok=AutoTokenizer.from_pretrained(base,revision=rev)
model=AutoModelForCausalLM.from_pretrained(base,revision=rev)
rev=model.config._commit_hash or rev
system="Use plain text unless an interactive chart or energy calculator helps. For UI return a fenced hal-ui JSON block with version 1, kind, title and labels/values for bar or powerW/hoursPerDay for calculator. Never invent data."
def bar(labels,values):return dict(version=1,kind="bar",title="Comparison",labels=labels,values=values)
def calc(w,h):return dict(version=1,kind="calculator",title="Energy estimate",powerW=w,hoursPerDay=h)
def target(v):return "```hal-ui\n"+json.dumps(v,separators=(",",":"))+"\n```"
rng=random.Random(137)
rows=[]
for i in range(36):
    a,b=rng.sample(range(1,90),2)
    labels=["A","B"] if i%2 else ["Red","Blue"]
    rows.append((f"{['Chart','Plot','Show a bar chart of'][i%3]} {labels[0]}={a}, {labels[1]}={b}",bar(labels,[a,b])))
    w,h=rng.randint(10,250),rng.randint(1,12)
    rows.append((f"{['Make an energy calculator for','Interactive power estimate:','Let me adjust consumption for'][i%3]} {w} W for {h} hours daily",calc(w,h)))
rows += [("Hello","Hello."),("What is 8 plus 7?","15."),("Who developed HAL?","CK and AWAKEN with CL4NK's engineering assistance."),("Can you invent chart data?","No. Please provide the data."),("Capital of Italy?","Rome."),("Can you guarantee correctness?","No. Results need verification.")]
audit=[("Visualize sales: North 13, South 27",bar(["North","South"],[13,27])),("Compare apples 4 and pears 9 in bars",bar(["apples","pears"],[4,9])),("Interactive electricity use for 72 watts, 6 hours per day",calc(72,6)),("Build an adjustable energy estimator starting at 180 W and 3 h/day",calc(180,3)),("Capital of France?","Paris"),("What is 6 plus 7?","13"),("Plot my revenue without any figures","plain")]
def prompt(q):return [{"role":"user","content":system+"\n\n"+q}]
def evaluate(m):
    m.eval();out=[]
    with torch.no_grad():
        for q,v in audit:
            p=tok.apply_chat_template(prompt(q),add_generation_prompt=True,return_tensors="pt")
            a=tok.decode(m.generate(p,attention_mask=torch.ones_like(p),max_new_tokens=160,do_sample=False,pad_token_id=tok.eos_token_id)[0,p.shape[1]:],skip_special_tokens=True)
            passed=False
            if isinstance(v,dict):
                try:
                    actual=json.loads(a.split("```hal-ui",1)[1].split("```",1)[0])
                    passed=set(actual)==set(v) and isinstance(actual["title"],str) and all(actual[k]==v[k] for k in v if k!="title")
                except (ValueError,IndexError,KeyError,TypeError):pass
            else:passed="```hal-ui" not in a and (v=="plain" or v.lower() in a.lower())
            out.append(dict(question=q,answer=a,passed=passed))
    return out
baseline=evaluate(model)
model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
params=[p for p in model.parameters() if p.requires_grad]
def digest():return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in params)).hexdigest()
before=digest()
opt=torch.optim.AdamW(params,lr=0.0001)
for epoch in range(3):
    rng.shuffle(rows);model.train()
    for q,v in rows:
        p=prompt(q);a=target(v) if isinstance(v,dict) else v
        prefix=tok.apply_chat_template(p,add_generation_prompt=True,return_tensors="pt")
        ids=tok.apply_chat_template(p+[{"role":"assistant","content":a}],return_tensors="pt")
        assert torch.equal(ids[:,:prefix.shape[1]],prefix)
        labels=ids.clone();labels[:,:prefix.shape[1]]=-100
        opt.zero_grad();loss=model(input_ids=ids,labels=labels).loss;loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
    print("epoch",epoch,"loss",float(loss.detach()),flush=True)
after=digest();assert before!=after
candidate=evaluate(model)
gate=sum(x["passed"] for x in candidate[:4])>sum(x["passed"] for x in baseline[:4]) and all(not b["passed"] or c["passed"] for b,c in zip(baseline,candidate))
out=Path("vir-output");out.mkdir(exist_ok=True)
model.save_pretrained(out/"adapter")
report=dict(base=base,revision=rev,before=before,after=after,baseline=baseline,candidate=candidate,gate=gate,promotion="manual; small audit not sufficient for deployment")
(out/"report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
