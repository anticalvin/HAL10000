"""Bounded derivative-free search over real LoRA tensors. Experimental only."""
import argparse, json, math, random
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--trials",type=int,default=8)
    p.add_argument("--out",default="evolution-output")
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    rng=random.Random(a.seed)
    tok=AutoTokenizer.from_pretrained(a.model)
    base=AutoModelForCausalLM.from_pretrained(a.model)
    model=get_peft_model(base,LoraConfig(r=4,lora_alpha=8,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM")).eval()
    params=[(n,w) for n,w in model.named_parameters() if w.requires_grad and "lora_B" in n]
    def examples(seed,n):
        r=random.Random(seed)
        return [(f"What is {x} + {y}? Answer with only the number.",str(x+y)) for x,y in [(r.randrange(10,90),r.randrange(10,90)) for _ in range(n)]]
    train=examples(11,32); holdout=examples(912,24)
    def encode(rows):
        result=[]
        for q,ans in rows:
            prefix=tok.apply_chat_template([{"role":"user","content":q}],tokenize=True,add_generation_prompt=True)
            full=tok.apply_chat_template([{"role":"user","content":q},{"role":"assistant","content":ans}],tokenize=True)
            if full[:len(prefix)]!=prefix: raise RuntimeError("Template mismatch")
            ids=torch.tensor([full]); labels=ids.clone();labels[:,:len(prefix)]=-100
            result.append((ids,labels))
        return result
    train_ids=encode(train); test_ids=encode(holdout)
    @torch.no_grad()
    def score(rows):
        return sum(float(model(input_ids=x,labels=y).loss) for x,y in rows)/len(rows)
    @torch.no_grad()
    def exact(rows):
        results=[]
        for q,ans in rows:
            x=tok.apply_chat_template([{"role":"user","content":q}],add_generation_prompt=True,return_tensors="pt")
            pred=tok.decode(model.generate(x,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)[0,x.shape[1]:],skip_special_tokens=True).strip()
            results.append({"q":q,"expected":ans,"actual":pred,"correct":pred==ans})
        return results
    baseline=score(test_ids); baseline_exact=exact(holdout)
    model.train()
    optimizer=torch.optim.AdamW([w for w in model.parameters() if w.requires_grad],lr=2e-4)
    for epoch in range(2):
        order=list(range(len(train_ids)))
        rng.shuffle(order)
        for i in order:
            x,y=train_ids[i]
            optimizer.zero_grad()
            loss=model(input_ids=x,labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w for w in model.parameters() if w.requires_grad],1.0)
            optimizer.step()
    model.eval()
    best=score(train_ids); log=[]
    with torch.no_grad():
        for i in range(a.trials):
            name,w=rng.choice(params); old=w.clone()
            scale=0.002
            w.add_(torch.randn_like(w)*scale)
            loss=score(train_ids)
            accepted=math.isfinite(loss) and loss<best
            if accepted: best=loss
            else: w.copy_(old)
            log.append({"trial":i,"tensor":name,"loss":loss if math.isfinite(loss) else None,"accepted":accepted})
            print(log[-1],flush=True)
    final=score(test_ids); final_exact=exact(holdout)
    out=Path(a.out);out.mkdir(exist_ok=False)
    model.save_pretrained(out/"adapter")
    (out/"report.json").write_text(json.dumps({"model":a.model,"baseline_holdout_loss":baseline,"candidate_holdout_loss":final,"baseline_exact":baseline_exact,"candidate_exact":final_exact,"trials":log,"gate_passed":final<baseline and sum(r["correct"] for r in final_exact)>=sum(r["correct"] for r in baseline_exact),"promotion":"manual only; narrow arithmetic experiment"},indent=2))
if __name__=="__main__":main()
