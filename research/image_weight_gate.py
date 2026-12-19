"""Evaluate independently reviewed baseline and candidate images; never auto-deploy.
Input JSON: {"baseline": {"case:seed": {"prompt_alignment": 0,...}},
"candidate": {...}}. Scores are points within the benchmark rubric.
"""
import json, sys, math
from pathlib import Path

def evaluate(spec, review):
    keys = {f"{c['id']}:{s}" for c in spec["cases"] for s in spec["seeds"]}
    rubric = spec["rubric"]
    totals = {}
    for name in ("baseline", "candidate"):
        rows = review[name]
        if set(rows) != keys:
            raise ValueError("Missing or unexpected image reviews")
        for row in rows.values():
            if set(row) != set(rubric) or any(not isinstance(row[k], (int,float)) or not math.isfinite(row[k]) or not 0 <= row[k] <= v for k,v in rubric.items()):
                raise ValueError("Invalid rubric score")
        totals[name] = {k:sum(v.values()) for k,v in rows.items()}
    delta = {k:totals["candidate"][k]-totals["baseline"][k] for k in keys}
    categories = {c["id"]:sum(delta[f"{c['id']}:{s}"] for s in spec["seeds"])/len(spec["seeds"]) for c in spec["cases"]}
    mean = sum(delta.values())/len(keys)
    return {"pairs":len(keys),"mean_improvement":mean,"category_deltas":categories,"quality_gate":mean>0 and min(categories.values())>=0,"perfect":all(v==100 for v in totals["candidate"].values())}

if __name__ == "__main__":
    spec=json.loads(Path(__file__).with_name("image_benchmark.json").read_text())
    print(json.dumps(evaluate(spec,json.loads(Path(sys.argv[1]).read_text())),indent=2))
