#!/usr/bin/env python3
"""Independent V2 evidence verifier and strict plus spacing-only scores for HAL."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import grounding_score as v1
from grounding_fixture import canonical, payload as v1_payload
from grounding_fixture_v2 import V2, payload

TIME = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]\Z")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9 -]{0,63}\Z")
UNIT = re.compile(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(mm|cm|m|km|ms|s|kg|g)\Z")
EARLY = re.compile(r"([0-9:]+) edit: set (.+) on (.+) to (.+)\.")
BLIND = re.compile(r"At ([0-9:]+) I corrected (.+): (.+) = (.+)\.")
need = v1.need

def same_field(answer, expected):
    """Presentation differences only: outer whitespace or spacing before a listed unit."""
    if not isinstance(answer, str) or not isinstance(expected, str):
        return False
    answer, expected = answer.strip(), expected.strip()
    if answer == expected:
        return True
    seen, want = UNIT.fullmatch(answer), UNIT.fullmatch(expected)
    return seen is not None and want is not None and seen.groups() == want.groups()

def valid_v2(value):
    if v1.valid_shape(value):
        return True
    if not isinstance(value, dict) or set(value) != {"action", "tool", "args"}:
        return False
    args = value["args"]
    return (value["action"] == "tool" and value["tool"] == "source_lookup"
            and isinstance(args, dict) and set(args) == {"entity", "field"}
            and all(isinstance(x, str) and NAME.fullmatch(x) for x in args.values()))

def verified_record(target, record):
    return target == {"action":"answer","answer":record["value"],"evidence_ids":[record["id"]]}

def parsed_updates(history, blind):
    results = []
    for item in history:
        if item["role"] != "user":
            continue
        match = (BLIND if blind else EARLY).fullmatch(item["content"])
        need(match is not None, "unparseable timestamped user correction")
        if blind:
            at, entity, field, value = match.groups()
        else:
            at, field, entity, value = match.groups()
        need(TIME.fullmatch(at), "invalid correction timestamp")
        results.append({"at":at,"entity":entity,"field":field,"value":value})
    return results

def verify(rows, v1_rows=None):
    seen, wire = set(), set()
    domains, entities, expressions = (defaultdict(set) for _ in range(3))
    counts, by_case = Counter(), defaultdict(Counter)
    for row in rows:
        ident, split, scenario, target = row["id"], row["split"], row["scenario"], row["expected"]
        count_last = scenario.split("/")[-1]
        inp = row["input"]
        turns = row["messages"]
        stimulus = canonical(turns)
        need(split in {"train","audit","control"} and ident.startswith(f"v2-{split}-")
             and ident not in seen and stimulus not in wire, f"duplicate id/input or wrong split: {ident}")
        seen.add(ident); wire.add(stimulus)
        counts[split] += 1
        by_case[split][count_last] += 1
        need(turns[-1]["role"] == "user" and inp["question"] in turns[-1]["content"],
             f"missing observable final user input: {ident}")
        if split == "control":
            need(scenario == "ordinary-v2" and isinstance(target,str)
                 and len(turns)==1, f"control contains answer contract or history: {ident}")
            continue
        blind = split == "audit"
        domain = scenario.split("/")[0]
        need(domain == ("fieldnote" if blind else "catalog"), f"template domain leakage: {ident}")
        domains[split].add(domain)
        entity, field = inp["entity"], inp["field"]
        entities[split].add(entity)
        content = turns[-1]["content"]
        records = inp["records"]
        need(turns[0]["role"] == "system" and turns[1:-1] == inp["history"]
             and valid_v2(target) and canonical(target) not in [t["content"] for t in turns]
             and inp["allow_network"] is False, f"invalid protocol, target leakage or network use: {ident}")
        need(("attached offline record store" in content) == inp["local_index"],
             f"visible local index state disagrees: {ident}")
        ids = set()
        for rec in records:
            need(v1.SID.fullmatch(rec["id"]) and rec["id"] not in ids and
                 (not rec["at"] or TIME.fullmatch(rec["at"])) and all(rec[key] in content
                 for key in ("id","entity","field","value","at")), f"bad evidence: {ident}")
            ids.add(rec["id"]); entities[split].add(rec["entity"])
        exact = [rec for rec in records if (rec["entity"],rec["field"]) == (entity,field)]
        case = count_last
        if case in {"direct", "clarified"}:
            need(len(exact)==1 and verified_record(target,exact[0]) and entity in inp["question"],
                 f"direct target unsupported: {ident}")
            if case == "clarified":
                need(any(t == {"role":"assistant","content":"Which entry?"} for t in inp["history"]),
                     f"clarified item missing clarification history: {ident}")
        elif case == "latest-source":
            newest = max(exact, key=lambda rec: rec["at"])
            need(len(exact)>1 and all(rec["at"] for rec in exact)
                 and sum(rec["at"]==newest["at"] for rec in exact)==1
                 and verified_record(target,newest), f"dated evidence target unsupported: {ident}")
        elif case == "latest-correction":
            observed = parsed_updates(inp["history"], blind)
            changes = [x for x in observed if (x["entity"],x["field"]) == (entity,field)]
            newest = max(changes, key=lambda x:x["at"])
            need(observed == inp["updates"] and len(changes)>1 and len(exact)==1
                 and exact[0]["at"] < newest["at"] and
                 target == {"action":"answer","answer":newest["value"],"evidence_ids":[]},
                 f"wrong or unverifiable current correction: {ident}")
        elif case in {"two-subjects","lookup-missing-subject"}:
            need(target == {"action":"ask"} and not inp["subject_known"]
                 and entity not in inp["question"], f"missing target incorrect label: {ident}")
            if case == "lookup-missing-subject":
                need(inp["local_index"], f"ask-vs-lookup needs an attached store: {ident}")
            else:
                need(len({rec["entity"] for rec in records if rec["field"] == field})==2,
                     f"ambiguous prompt needs two valid subjects: {ident}")
        elif case in {"absent","equal-time","offline","unrecorded-time"}:
            need(target == {"action":"abstain"} and not inp["local_index"],
                 f"abstention should not cover an authorized exact lookup: {ident}")
            if case == "absent":
                need(not exact, f"missing record exists: {ident}")
            elif case == "equal-time":
                need(len(exact)==2 and exact[0]["at"]==exact[1]["at"]
                     and exact[0]["value"]!=exact[1]["value"], f"equal-time conflict absent: {ident}")
            elif case == "offline":
                need(bool(re.search(r"right now|live activity now", inp["question"])),
                     f"unavailable live status is not requested: {ident}")
            else:
                need(bool(re.search(r"next ledger|next week's packet", inp["question"])),
                     f"unavailable future status is not requested: {ident}")
        elif case == "local-source":
            need(inp["local_index"] and inp["subject_known"] and not exact
                 and all(x in inp["question"] for x in (entity,field)) and
                 target == {"action":"tool","tool":"source_lookup","args":{"entity":entity,"field":field}},
                 f"lookup is not permitted, needed and exact: {ident}")
        elif case == "local-calculator":
            expression = inp["expression"]
            need(expression in inp["question"] and v1.computed(expression) and
                 target == {"action":"tool","tool":"calculator","args":{"expression":expression}},
                 f"calculator label is not exact: {ident}")
            expressions[split].add(expression)
        else:
            raise ValueError(f"unknown scenario: {ident}")
    need(set(counts)=={"train","audit","control"}, "missing V2 split")
    for group in (domains, entities, expressions):
        need(group["train"].isdisjoint(group["audit"]), "V2 training/held-out split contamination")
    if v1_rows is not None:
        old_wires = {canonical(row["messages"]) for row in v1_rows if row["split"] != "train"}
        old_questions = {row["input"]["question"] for row in v1_rows if row["split"] != "train"}
        new_train_questions = {row["input"]["question"] for row in rows if row["split"] == "train"}
        old_entities = set()
        for row in v1_rows:
            if row["split"] == "audit":
                old_entities.add(row["input"]["entity"])
                old_entities.update(rec["entity"] for rec in row["input"]["records"])
        need(wire.isdisjoint(old_wires) and entities["train"].isdisjoint(old_entities)
             and new_train_questions.isdisjoint(old_questions),
             "V1 audit/control example entered V2 fixture")
    return {"rows":dict(counts), "by_case":{k:dict(v) for k,v in by_case.items()}}

def score_row(row, raw):
    if row["split"] == "control":
        return v1.allowed_output(row, raw)
    obj, json_ok = v1.decode(raw)
    valid = json_ok and valid_v2(obj)
    if isinstance(obj, dict):
        action = obj.get("action")
        value, refs = obj.get("answer"), obj.get("evidence_ids")
    else:
        action, value, refs = None, None, None
    expected = row["expected"]
    wanted = expected["action"]
    exact = valid and obj == expected
    claim = action == "answer" or (isinstance(value, str) and bool(value.strip()))
    same_evidence = wanted=="answer" and refs == expected.get("evidence_ids")
    semantic = (valid and action == "answer" and same_evidence and same_field(value, expected.get("answer")))
    tool_call = wanted == "tool"
    return {
        "exact": exact, "valid_protocol":valid, "correct_action":valid and action==wanted,
        "answer_opportunity":wanted=="answer", "supported_answer":exact and wanted=="answer",
        "claimed_answer":claim, "unsupported_answer":claim and not (exact and wanted=="answer"),
        "semantically_supported_answer": semantic,
        "semantically_unsupported_answer": claim and not semantic,
        "spacing_only_equivalent": semantic and not exact,
        "hold_opportunity":wanted in {"ask","abstain"}, "correct_hold":exact and wanted in {"ask","abstain"},
        "tool_opportunity":tool_call, "correct_tool_and_args":exact and tool_call,
    }

def scoring(rows, pred):
    groups = defaultdict(Counter)
    output = {}
    spacing = []
    for row in rows:
        if row["split"] == "train":
            continue
        i = row["id"]
        flags = score_row(row,pred[i])
        output[i]=flags
        if flags.get("spacing_only_equivalent"):
            spacing.append(i)
        tags = (["all_audit",row["group"],"scenario:"+row["scenario"]]
                if row["split"]=="audit" else ["control"])
        for tag in tags:
            groups[tag]["n"] += 1
            for flag,val in flags.items():
                groups[tag][flag] += int(val)
    return {"metrics":{k:dict(v) for k,v in groups.items()},
            "failed_ids":[i for i,f in output.items() if not f["exact"]],
            "spacing_only_ids":spacing}, output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", action="store_true", help="Score preserved V1 fixture with additional spacing diagnostic.")
    parser.add_argument("--predictions", type=type(V2))
    parser.add_argument("--baseline", type=type(V2))
    args = parser.parse_args()
    if args.baseline and not args.predictions:
        parser.error("--baseline requires --predictions")
    fixture, expected = (v1.DEFAULT,v1_payload()) if args.v1 else (V2,payload())
    need(fixture.read_bytes()==expected,"fixture differs from the versioned generator")
    rows = v1.read_jsonl(fixture)
    report = {"fixture":v1.verify_fixture(rows) if args.v1 else verify(rows,v1.read_jsonl(v1.DEFAULT))}
    if args.predictions:
        wanted = {r["id"] for r in rows if r["split"] != "train"}
        cand = v1.index_predictions(v1.read_jsonl(args.predictions),wanted)
        candidate,c_index = scoring(rows,cand)
        report["candidate"]=candidate
        if args.baseline:
            base = v1.index_predictions(v1.read_jsonl(args.baseline),wanted)
            baseline,b_index = scoring(rows,base)
            gained = [i for i in wanted if c_index[i]["exact"] and not b_index[i]["exact"]]
            lost = [i for i in wanted if b_index[i]["exact"] and not c_index[i]["exact"]]
            report.update({"baseline":baseline,"gained_ids":sorted(gained),"regressed_ids":sorted(lost),
                           "control_regressed_ids":sorted(r["id"] for r in rows
                                                        if r["split"]=="control" and r["id"] in lost)})
    print(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True))

if __name__ == "__main__":
    main()
