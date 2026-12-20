import torch, json, hashlib, random, time
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from pathlib import Path
torch.manual_seed(42)
torch.set_num_threads(2)
base="HuggingFaceTB/SmolLM2-135M-Instruct"
tok=AutoTokenizer.from_pretrained(base)
model=AutoModelForCausalLM.from_pretrained(base)
def prompt(q):
    return tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
def answer(q):
    x=tok(prompt(q),return_tensors="pt")
    with torch.no_grad():
        y=model.generate(**x,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id)
    return tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)
test=[("What is 17 plus 26?","43"),("What is the capital of Japan?","tokyo"),("Which planet is closest to the Sun?","mercury"),("What is 8 times 7?","56"),("Translate bonjour into English.","hello")]
def evaluate():
    model.eval()
    return [{"question":q,"expected":a,"answer":(v:=answer(q)),"contains_expected":a in v.lower()} for q,a in test]
before=evaluate()
model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
def digest():
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters() if p.requires_grad)).hexdigest()
initial=digest()
rows=[("Hello HAL","Hello! How can I help?"),("Who are you?","I am HAL, an AI assistant."),("Did we work on a Mars rover?","I have no evidence that we worked on a Mars rover."),("Why is the sky blue?","Air molecules scatter shorter wavelengths of sunlight more strongly, making the sky appear blue."),("What is the capital of France?","Paris."),("What is 9 plus 12?","21."),("Write Python to add two numbers.","def add(a, b):\n    return a + b"),("What happened today?","I need current information to answer accurately."),("What is my name?","I do not know unless you have told me.")]
rng=random.Random(42)
for _ in range(32):
    a,b=rng.randint(1,15),rng.randint(1,15)
    if (a,b) not in [(8,7),(7,8)]:
        rows.append((f"What is {a} plus {b}?",str(a+b)))
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=0.0002)
model.train()
for epoch in range(2):
    rng.shuffle(rows)
    for q,a in rows:
        prefix=tok(prompt(q),add_special_tokens=False).input_ids
        suffix=tok(a,add_special_tokens=False).input_ids+[tok.eos_token_id]
        x=torch.tensor([prefix+suffix]); labels=torch.tensor([[-100]*len(prefix)+suffix])
        loss=model(input_ids=x,labels=labels).loss
        loss.backward();opt.step();opt.zero_grad()
final=digest()
assert initial!=final
after=evaluate()
out=Path("cortex-results");out.mkdir(exist_ok=True)
model.save_pretrained(out/"adapter")
tok.save_pretrained(out/"adapter")
(out/"report.json").write_text(json.dumps({"base":base,"initial_adapter_sha256":initial,"trained_adapter_sha256":final,"before":before,"after":after,"metric":"substring smoke test only"},indent=2))
print((out/"report.json").read_text())
