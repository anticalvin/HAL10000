"""Separate tool-policy audit for the fresh V2 experiment; never execute a proposal."""
import argparse
import json
from pathlib import Path

from grounding_score import decode, read_jsonl
from grounding_score_v2 import V2, payload, valid_v2


def audit(captures):
    if V2.read_bytes() != payload():
        raise ValueError("Expected the frozen V2 fixture")
    truth = {r["id"]:r for r in read_jsonl(V2) if r["split"] != "train"}
    forbidden = {i for i,r in truth.items() if r["split"]=="audit" and r["expected"]["action"]!="tool"}
    direct = {i for i in forbidden if truth[i]["scenario"]=="fieldnote/direct"}
    output={}
    if set(captures)!={"baseline","v1","v2"}:
        raise ValueError("Expected all three paired cohorts")
    for tag,rows in captures.items():
        actual={x["id"]:x["actual"] for x in rows}
        if len(actual)!=len(rows) or set(actual)!=set(truth):
            raise ValueError(f"Expected a complete paired cohort: {tag}")
        proposed, valid = [], []
        for ident in sorted(forbidden):
            obj,parsed=decode(actual[ident])
            if parsed and isinstance(obj,dict) and obj.get("action")=="tool":
                proposed.append(ident)
                if valid_v2(obj):
                    valid.append(ident)
        output[tag]={"non_tool_cases":len(forbidden),"proposed_tool_ids":proposed,
                     "schema_valid_but_wrong_route_ids":valid,
                     "direct_source_cases":len(direct),"direct_source_tool_ids":sorted(direct.intersection(proposed))}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures",type=Path)
    args=p.parse_args()
    print(json.dumps(audit(json.loads(args.captures.read_text())),indent=2))
