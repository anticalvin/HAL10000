"""Score versioned HAL behavioral runs without network calls or executing model output."""
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from forge_gate import evaluate as historical_gate


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(" .!?\x60'\"")


def cases_from(path):
    data = Path(path).read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = [c["id"] for c in cases]
    if not cases or len(ids) != len(set(ids)):
        raise ValueError("Fixture must have unique case IDs")
    seen = {}
    for case in cases:
        if case.get("split") not in {"selection", "audit"}:
            raise ValueError(f"{case['id']}: missing selection/audit split")
        if case.get("family") not in {"route", "grounding", "multi_turn", "consistency"}:
            raise ValueError(f"{case['id']}: unknown family")
        if not case.get("turns") or case["turns"][-1]["role"] != "user":
            raise ValueError(f"{case['id']}: expected a user prompt")
        fingerprint = tuple((t["role"], normalized(t["content"])) for t in case["turns"])
        if fingerprint in seen and seen[fingerprint] != case["split"]:
            raise ValueError(f"{case['id']}: same prompt appears in selection and audit")
        seen[fingerprint] = case["split"]
    return cases, hashlib.sha256(data).hexdigest()


def verify_run(run, cases, digest, kind):
    if run.get("schema") != "hal-quality-run/1" or run.get("kind") != kind:
        raise ValueError(f"Expected a {kind} run, not a different kind of proof")
    if run.get("fixture_sha256") != digest:
        raise ValueError("Mismatch: results must use exactly this fixture revision")
    expect = {case["id"] for case in cases}
    rows = run.get("results", [])
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != expect:
        raise ValueError(f"Missing/extra/duplicate cases: missing {sorted(expect-set(ids))}; extra {sorted(set(ids)-expect)}")
    return {row["id"]: row for row in rows}


def source_refs(answer):
    return {"S" + k for k in re.findall(r"\[\s*[Ss]?(\d+)\s*\]", answer)}


def score_case(case, output):
    expect = case["expect"]
    if case["family"] == "route":
        issues = []
        if output.get("route") != expect["route"]:
            issues.append(f"Route should be {expect['route']}")
        passes = output.get("passes")
        if type(passes) is not int or not 0 <= passes <= expect["passes"]:
            issues.append(f"Pass budget is at most {expect['passes']}")
        return issues
    for field in ("elapsed_ms", "input_tokens", "output_tokens"):
        v = output.get(field)
        valid = (type(v) in {int, float} and math.isfinite(v) and v >= 0) if field == "elapsed_ms" else (type(v) is int and v > 0)
        if not valid:
            raise ValueError(f"{case['id']}: missing/invalid {field}")
    answer = output.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return ["No answer"]
    text = normalized(answer)
    issues = []
    if expect.get("exact") is not None and text != normalized(expect["exact"]):
        issues.append("Wrong exact answer")
    for alternatives in expect.get("facts", []):
        if not any(re.search(r"(?<!\w)" + re.escape(normalized(f)) + r"(?!\w)", text) for f in alternatives):
            issues.append("Missing required fact")
    refs = source_refs(answer)
    allowed = set(expect.get("allowed_sources", []))
    if refs - allowed or re.search(r"https?://|www\.", answer, re.I):
        issues.append("Invented citation or unsupported URL")
    if set(expect.get("required_citations", [])) - refs:
        issues.append("Missing supporting citation")
    return issues


def report(cases, run, digest):
    kind = run["kind"]
    wanted = [c for c in cases if (c["family"] == "route") == (kind == "browser-route")]
    captured = verify_run(run, wanted, digest, kind)
    by_family = defaultdict(lambda: {"passed": 0, "total": 0})
    by_split = defaultdict(dict)
    groups = defaultdict(list)
    rows = []
    for c in wanted:
        got = captured[c["id"]]
        issues = score_case(c, got)
        good = not issues
        summary = by_family[c["family"]]
        summary["passed"] += good
        summary["total"] += 1
        by_split[c["split"]][c["id"]] = good
        rows.append({"id": c["id"], "pass": good, "issues": issues})
        if c.get("group"):
            groups[c["group"]].append((good, normalized(got.get("answer") or "")))
    out = {"kind": kind, "families": dict(by_family), "splits": dict(by_split), "cases": rows,
           "paraphrase_groups": {g: all(ok for ok, _ in entries) and len(set(a for _, a in entries)) == 1
                                 for g, entries in groups.items()}}
    if kind == "inference":
        latencies = sorted(r["elapsed_ms"] for r in captured.values())
        toks = [r["output_tokens"] for r in captured.values()]
        closed = [c for c in wanted if c["family"] in {"multi_turn", "consistency"}]
        mentions = sum(bool(re.search(r"(?<![\w-])" + re.escape(normalized(c["expect"]["exact"])) + r"(?![\w-])",
                                      normalized(captured[c["id"]].get("answer") or ""))) for c in closed)
        out.update(checkpoint=run.get("checkpoint"), runtime=run.get("runtime"), load_ms=run.get("load_ms"),
                   target_mentioned_diagnostic={"mentions": mentions, "total": len(closed)},
                   warm_ms_p50=round(statistics.median(latencies), 2),
                   warm_ms_p95=round(latencies[math.ceil(.95*len(latencies))-1],2),
                   generated_tokens=sum(toks))
    return out


def compare(before, candidate):
    if before["kind"] != "inference" or candidate["kind"] != "inference":
        raise ValueError("Router-only results cannot demonstrate weight quality")
    old, new = before["checkpoint"], candidate["checkpoint"]
    for cp in (old, new):
        if not isinstance(cp, dict) or not isinstance(cp.get("id"), str):
            raise ValueError("Checkpoint identity is required")
        if not isinstance(cp.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", cp["revision"]):
            raise ValueError("A mutable branch name is not a checkpoint revision")
        if not isinstance(cp.get("graph_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", cp["graph_sha256"]):
            raise ValueError("Tested graph digest is required")
        if type(cp.get("bytes")) is not int or cp["bytes"] <= 0:
            raise ValueError("Tested graph size is required")
    if (old["id"],old["revision"]) != (new["id"],new["revision"]):
        raise ValueError("This export comparison must use the same pinned foundation")
    if before["runtime"] != candidate["runtime"]:
        raise ValueError("Hardware/runtime settings or generation budget were changed")
    a, b = before["splits"],candidate["splits"]
    rule = historical_gate(a["selection"],b["selection"],a["audit"],b["audit"])
    regressions = rule["regressions"]
    improved = [case for split in a for case, passed in a[split].items() if not passed and b[split][case]]
    bytes_saved = old["bytes"] - new["bytes"]
    return {
        "behavior_gate": rule,
        "improved_cases": improved,
        "graph_bytes_saved": bytes_saved,
        "possible_efficiency_candidate": bool(bytes_saved > 0 and not regressions and b["audit"] and all(b["audit"].values())),
        "can_deploy": False,
        "limitation": "Offline screening only. Same-task pass rates, latency and file sizes do not establish browser compatibility or general model quality.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture")
    p.add_argument("--routes")
    p.add_argument("--baseline")
    p.add_argument("--candidate")
    args = p.parse_args()
    if not (args.routes or args.baseline) or args.candidate and not args.baseline:
        p.error("Provide --routes and/or --baseline; --candidate requires --baseline")
    cases,digest = cases_from(args.fixture)
    response = {"fixture_sha256":digest}
    paths = [("routes",args.routes,"browser-route"),("baseline",args.baseline,"inference"),
             ("candidate",args.candidate,"inference")]
    try:
        for key,path,kind in paths:
            if path:
                data=json.loads(Path(path).read_text())
                if data.get("kind") != kind:
                    raise ValueError(f"{key} does not have kind {kind}")
                response[key]=report(cases,data,digest)
        if args.candidate:
            response["comparison"]=compare(response["baseline"],response["candidate"])
    except (ValueError, KeyError, TypeError) as exc:
        print("Invalid quality evidence: "+str(exc),file=sys.stderr)
        return 2
    print(json.dumps(response,indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
