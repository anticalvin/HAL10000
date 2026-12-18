"""Neural Forge: experimental LoRA weight training, never deploy automatically."""
import argparse, json, hashlib, random
from pathlib import Path

def curriculum():
    rows=[]
    def add(q,a): rows.append((q,a))
    for i in range(1,65):
        a,b=i*3+1,i+7
        add(f"What is {a} + {b}?",str(a+b))
        add(f"What is {a} times {b}?",str(a*b))
        add(f"Find the next term: {i}, {i+3}, {i+6}, {i+9}.",str(i+12))
    for q,a in [
        ("Who created HAL?","HAL is an experimental AWAKEN assistant built by CK using open-weight models."),
        ("Can you verify code just by reading it?","No. Inspection can find defects, but execution and tests provide additional evidence."),
        ("Create an image of a blue dog.","IMAGE_TOOL: a blue dog, expressive anime illustration"),
        ("Paint yourself in oils.","IMAGE_TOOL: a circular black machine lens with a glowing red eye, oil painting"),
        ("What is today's news?","I need current web evidence to answer reliably."),
        ("Write JavaScript to sum an array.","Use reduce with an initial value of zero.\n```javascript\nconst sum = xs => xs.reduce((a,b)=>a+b,0);\n```"),
        ("Fix calling a missing object method.","Define the method before calling it, or remove the invalid call. Test the corrected program."),
        ("What does a passing syntax check prove?","Only that the checked syntax parses, not that the program behaves correctly."),
        ("Write a JavaScript function to reverse a string.","```javascript\nconst reverse = s => Array.from(s).reverse().join('');\n```"),
        ("What is the exact temperature outside my house?","I cannot know without current local measurements.")
    ]: add(q,a)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--revision",default="main")
    p.add_argument("--out",default="forge-output")
    p.add_argument("--steps",type=int,default=40)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    rows=curriculum()
    if args.dry_run:
        print(json.dumps({"examples":len(rows),"model":args.model,"steps":args.steps}));return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(42)
    device="cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    tok=AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,torch_dtype=torch.float32).to(device)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    inventory=[{"name":n,"shape":list(w.shape),"dtype":str(w.dtype)} for n,w in model.named_parameters()]
    (out/"inventory.json").write_text(json.dumps(inventory,indent=2))
    def evaluate(m):
        m.eval(); results=[]
        for q,a in [("What is 207 + 83?","290"),("What is 73 times 19?","1387"),("Find the next term: 101, 104, 107, 110.","113")]:
            ids=tok.apply_chat_template([{"role":"user","content":q}],add_generation_prompt=True,return_tensors="pt").to(device)
            with torch.no_grad(): pred=tok.decode(m.generate(ids,max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id)[0,ids.shape[1]:],skip_special_tokens=True).strip()
            results.append({"question":q,"expected":a,"prediction":pred,"exact":pred==a})
        return results
    baseline=evaluate(model)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    params=[w for w in model.parameters() if w.requires_grad]
    def digest(): return hashlib.sha256(b"".join(w.detach().cpu().numpy().tobytes() for w in params)).hexdigest()
    before=digest()
    opt=torch.optim.AdamW(params,lr=1e-4)
    rng=random.Random(42); model.train(); model.config.use_cache=False
    for step in range(args.steps):
        q,a=rng.choice(rows)
        prompt=[{"role":"user","content":q}]
        prefix=tok.apply_chat_template(prompt,add_generation_prompt=True,return_tensors="pt")
        ids=tok.apply_chat_template(prompt+[{"role":"assistant","content":a}],return_tensors="pt")
        if not torch.equal(ids[:,:prefix.shape[1]],prefix): raise RuntimeError("Chat template prefix mismatch")
        labels=ids.clone();labels[:,:prefix.shape[1]]=-100
        opt.zero_grad();loss=model(input_ids=ids.to(device),labels=labels.to(device)).loss
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step()
        print(step,float(loss.detach()),flush=True)
    after=digest()
    if before==after: raise RuntimeError("No weight change")
    model.save_pretrained(out/"adapter")
    candidate=evaluate(model)
    merged=model.merge_and_unload();merged.save_pretrained(out/"merged",safe_serialization=True);tok.save_pretrained(out/"merged")
    (out/"report.json").write_text(json.dumps({"base":args.model,"revision":args.revision,"device":device,"adapter_before":before,"adapter_after":after,"baseline":baseline,"candidate":candidate,"promotion":"manual; tiny smoke benchmark is insufficient"},indent=2))
if __name__=="__main__": main()
