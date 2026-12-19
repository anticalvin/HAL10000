"""Reproducible bounded Code Forge experiment runner."""
import argparse, hashlib, itertools, json, pathlib, subprocess, sys, time, math
def plan(cfg):
    if cfg.get("goal")!="coding": raise ValueError("Only coding is supported by this runner")
    models=cfg.get("models",["smol"])
    rates=cfg.get("learning_rates",[0.00005])
    seeds=cfg.get("seeds",[42])
    epochs=cfg.get("epochs",3)
    if not all(isinstance(x,list) and x for x in (models,rates,seeds)): raise ValueError("Empty sweep")
    if any(x not in ("smol","qwen") for x in models): raise ValueError("Unknown model")
    if any(type(x) not in (int,float) or not math.isfinite(x) or not 0<x<=0.001 for x in rates): raise ValueError("Invalid learning rate")
    if any(type(x) is not int or not 0<=x<2**31 for x in seeds): raise ValueError("Invalid seed")
    if type(epochs) is not int or not 1<=epochs<=6: raise ValueError("Invalid epochs")
    if len(models)*len(rates)*len(seeds)>8: raise ValueError("Maximum eight trials")
    return [dict(model=m,lr=l,seed=s,epochs=epochs) for m,l,s in itertools.product(models,rates,seeds)]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("config");p.add_argument("--out",default="forge-experiments");p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();cfg=json.loads(pathlib.Path(a.config).read_text());trials=plan(cfg)
    if a.dry_run: print(json.dumps(trials,indent=2));return
    root=pathlib.Path(a.out);root.mkdir(exist_ok=False)
    source=pathlib.Path(__file__).with_name("code_forge.py")
    manifest=dict(config=cfg,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),trials=[])
    def save(): (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    save()
    for i,t in enumerate(trials):
        dest=root/f"trial-{i:02d}"
        cmd=[sys.executable,str(source),"--out",str(dest)]
        for k,v in t.items():cmd.extend(["--"+k,str(v)])
        record=dict(config=t,command=cmd,status="running");manifest["trials"].append(record);save()
        start=time.monotonic()
        with (root/f"trial-{i:02d}.log").open("w") as log:
            try:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=5400)
                record.update(status="completed" if result.returncode==0 else "failed",returncode=result.returncode)
            except subprocess.TimeoutExpired:record.update(status="timeout")
        record["seconds"]=round(time.monotonic()-start,2)
        report=dest/"report.json"
        if report.exists():
            data=json.loads(report.read_text());record.update(gate=data.get("gate"),before=data.get("before"),after=data.get("after"),baseline=sum(x["passed"] for x in data["baseline"]),epochs=[{"epoch":x["epoch"],"score":x["score"]} for x in data["epochs"]])
        save()
    print(json.dumps(manifest,indent=2))
    if any(t["status"]!="completed" for t in manifest["trials"]):sys.exit(1)
if __name__=="__main__":main()
