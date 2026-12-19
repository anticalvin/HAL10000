"""Train a compact residual detail restoration network on local licensed photos.
This is a separate detail model, not a modification of NanoDiffuser weights.
Run: python research/detail_forge.py --train /path/train --audit /path/audit
"""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from torch import nn
from PIL import Image
import numpy as np
import torch.nn.functional as F

class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,3,3,padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return (x+0.15*torch.tanh(self.net(x))).clamp(0,1)

def files(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".png",".jpg",".jpeg",".webp"})
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def patch(p,rng):
    with Image.open(p) as im:
        im=im.convert("RGB")
        w,h=im.size
        if min(w,h)<128: raise ValueError(f"Image too small: {p}")
        x,y=rng.randrange(w-127),rng.randrange(h-127)
        target=torch.from_numpy(np.array(im.crop((x,y,x+128,y+128)),dtype=np.float32)/255).permute(2,0,1)[None]
    low=F.interpolate(F.interpolate(target,scale_factor=.5,mode="area"),size=(128,128),mode="bicubic",align_corners=False).clamp(0,1)
    return low,target

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",required=True);ap.add_argument("--audit",required=True)
    ap.add_argument("--epochs",type=int,default=4);ap.add_argument("--out",default="detail-output")
    a=ap.parse_args();torch.manual_seed(42);torch.set_num_threads(2)
    train,audit=files(a.train),files(a.audit)
    if len(train)<16 or len(audit)<8: raise ValueError("Need at least 16 training and 8 independent audit photos")
    if {digest(p) for p in train}&{digest(p) for p in audit}: raise ValueError("Exact duplicate across splits")
    model=Detail();opt=torch.optim.AdamW(model.parameters(),lr=.001);rng=random.Random(42)
    for epoch in range(a.epochs):
        model.train()
        for p in rng.sample(train,len(train)):
            x,y=patch(p,rng);pred=model(x)
            loss=F.l1_loss(pred,y)+.2*F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],y[:,:,:,1:]-y[:,:,:,:-1])
            opt.zero_grad();loss.backward();opt.step()
    model.eval();rows=[]
    with torch.no_grad():
        for p in audit:
            x,y=patch(p,random.Random(137));z=model(x)
            rows.append({"file":p.name,"baseline_mse":F.mse_loss(x,y).item(),"candidate_mse":F.mse_loss(z,y).item()})
    eligible=all(r["candidate_mse"]<=r["baseline_mse"] for r in rows) and sum(r["candidate_mse"] for r in rows)<sum(r["baseline_mse"] for r in rows)
    out=Path(a.out);out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps({"eligible":eligible,"audit":rows,"parameters":sum(p.numel() for p in model.parameters()),"scope":"synthetic downsampling restoration only"},indent=2))
    if eligible:
        torch.save(model.state_dict(),out/"detail.pt")
        torch.onnx.export(model,torch.zeros(1,3,128,128),out/"detail.onnx",input_names=["image"],output_names=["restored"],opset_version=17)
if __name__=="__main__":main()
