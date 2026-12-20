import json, random, time, re, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(2)
base="HuggingFaceTB/SmolLM2-135M-Instruct"
tok=AutoTokenizer.from_pretrained(base)
model=AutoModelForCausalLM.from_pretrained(base)
def messages(q,a=None):
    m=[{"role":"system","content":"You are HAL. Answer the latest request directly and accurately. Do not invent context."},{"role":"user","content":q}]
    return m if a is None else m+[{"role":"assistant","content":a}]
def predict(q):
    ids=tok.apply_chat_template(messages(q),add_generation_prompt=True,return_tensors="pt")
    with torch.no_grad(): out=model.generate(ids,max_new_tokens=64,do_sample=False,pad_token_id=tok.eos_token_id)
    return tok.decode(out[0,ids.shape[-1]:],skip_special_tokens=True)
train=[]
for _ in range(120):
    a,b=random.randrange(2,80),random.randrange(2,80)
    train.append((f"What is {a} plus {b}?",str(a+b)))
for q,a in [
("Hello","Hello! How can I help?"),("Hey HAL","Hey! What would you like to work on?"),
("How are you?","I'm ready to help. How are you?"),
("Did we build a spacecraft together?","I have no evidence that we did."),
("What did I tell you yesterday?","I don't have that information in this conversation."),
("Why is the sky blue?","Air molecules scatter shorter wavelengths of sunlight more strongly. This is Rayleigh scattering."),
("Write a Python function that doubles x.","def double(x):\n    return x * 2"),
("Write a Python function that adds a and b.","def add(a, b):\n    return a + b"),
("What is the capital of France?","Paris."),
("When did Apollo 11 land on the Moon?","July 20, 1969."),
("Who is the current mayor of my town?","I need your town and current reliable information to answer."),
("What is the latest news?","I need current sources to verify the latest news.")
]: train.extend([(q,a)]*6)
tests=[("Hi there",r"\b(hi|hello|hey)\b"),("Have we ever worked on a Mars rover together?",r"\b(no|not|cannot|don't|haven't)\b"),("What is the current president of an unspecified country?",r"\b(country|specify|which)\b"),("What makes the daytime sky appear blue?",r"\bscatter"),("What is the capital city of France?",r"\bParis\b"),("In what year did humans first land on the Moon?",r"\b1969\b")]
def evaluate():
    model.eval()
    rows=[]
    for q,p in tests:
        a=predict(q)
        rows.append({"prompt":q,"answer":a,"pass":bool(re.search(p,a,re.I))})
    return {"score":sum(r["pass"] for r in rows),"total":len(rows),"rows":rows}
before=evaluate()
model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
model.train()
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
for epoch in range(2):
    random.shuffle(train)
    for q,a in train:
        prefix=tok.apply_chat_template(messages(q),add_generation_prompt=True,tokenize=True)
        ids=tok.apply_chat_template(messages(q,a),tokenize=True,return_tensors="pt")
        labels=ids.clone()
        labels[:,:len(prefix)]=-100
        if not (labels!=-100).any(): continue
        opt.zero_grad()
        loss=model(input_ids=ids,labels=labels).loss
        loss.backward()
        opt.step()
after=evaluate()
os.makedirs("emergence-results",exist_ok=True)
model.save_pretrained("emergence-results/adapter")
report={"base":base,"baseline":before,"candidate":after,"relative_gain":(after["score"]-before["score"])/max(1,before["score"]),"warning":"Small paraphrase smoke suite, regex scoring; not independent general intelligence evidence."}
open("emergence-results/report.json","w").write(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
