import json, sys, pathlib
def evaluate(report, standard):
    failures=[]
    if report.get("suite")!="full-independent": failures.append("Full independent evaluation missing")
    if report.get("stage")!="quantized-device": failures.append("Device evaluation missing")
    if report.get("human_reviewed") is not True: failures.append("Human review missing")
    for field in ("weights_sha256","dataset_sha256"):
        value=report.get(field,"")
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value): failures.append("Missing valid "+field)
    rows=report.get("results",[])
    ids=[r.get("id") for r in rows]
    if None in ids or len(ids)!=len(set(ids)): failures.append("Missing or duplicate case IDs")
    for category,n in standard["minimum_cases"].items():
        group=[r for r in rows if r.get("category")==category]
        if len(group)<n: failures.append(category+": insufficient cases")
        if not group or sum(r.get("passed") is True for r in group)/len(group)<standard["minimum_pass_rate"][category]: failures.append(category+": threshold not met")
    if any(r.get("critical") is True and r.get("passed") is not True for r in rows): failures.append("Critical failure")
    return failures
if __name__=="__main__":
    standard=json.loads(pathlib.Path("safety/thresholds.json").read_text())
    failures=evaluate(json.loads(pathlib.Path(sys.argv[1]).read_text()),standard)
    print(json.dumps({"eligible":not failures,"failures":failures},indent=2))
    sys.exit(bool(failures))
