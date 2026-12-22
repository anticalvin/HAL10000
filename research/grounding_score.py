#!/usr/bin/env python3
"""Validate HAL grounding fixture and compare raw held-out model outputs, offline."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from grounding_fixture import DEFAULT, canonical, payload

MODES = {
    "answer": {"action", "answer", "evidence_ids"},
    "abstain": {"action"},
    "ask": {"action"},
    "tool": {"action", "tool", "args"},
}
EXPR = re.compile(r"([0-9]{1,3}) ([+*-]) ([0-9]{1,3})\Z")
SID = re.compile(r"S[1-9][0-9]*\Z")
CORRECTION = re.compile(r"Correction: the (.+) for (.+) is (.+), not (.+)\.")
SPLITS = {"train", "audit", "control"}

def need(ok, label):
    if not ok:
        raise ValueError(label)

def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result

def loads(line):
    def bad_constant(token):
        raise ValueError(f"non-JSON constant: {token}")
    return json.loads(line, object_pairs_hook=unique_keys, parse_constant=bad_constant)

def read_jsonl(path):
    return [loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def expression_parts(value):
    return EXPR.fullmatch(value) if isinstance(value, str) else None

def computed(value):
    match = expression_parts(value)
    need(match is not None, "non-canonical calculator expression")
    a, op, b = match.groups()
    a, b = int(a), int(b)
    return str({"+": a + b, "-": a - b, "*": a * b}[op])

def valid_shape(obj):
    if not isinstance(obj, dict):
        return False
    action = obj.get("action")
    if not isinstance(action, str) or action not in MODES or set(obj) != MODES[action]:
        return False
    if action == "answer":
        refs = obj["evidence_ids"]
        return (isinstance(obj["answer"], str) and bool(obj["answer"].strip())
                and isinstance(refs, list)
                and all(isinstance(ref, str) and SID.fullmatch(ref) for ref in refs)
                and len(refs) == len(set(refs)))
    if action == "tool":
        args = obj["args"]
        return (obj["tool"] == "calculator" and isinstance(args, dict)
                and set(args) == {"expression"} and expression_parts(args["expression"]) is not None)
    return True

def verify_fixture(rows):
    ids = set()
    unique_turns = set()
    by_split = Counter()
    entities = defaultdict(set)
    scenarios = defaultdict(set)
    expressions = defaultdict(set)
    truth = defaultdict(Counter)
    for row in rows:
        ident, split = row["id"], row["split"]
        need(split in SPLITS and ident not in ids, f"bad split or duplicate: {ident}")
        ids.add(ident)
        by_split[split] += 1
        wire = canonical(row["messages"])
        need(wire not in unique_turns, f"duplicated observable input: {ident}")
        unique_turns.add(wire)
        expected = row["expected"]
        datum = row["input"]
        need(row["messages"][-1]["role"] == "user", f"missing completion stimulus: {ident}")
        turntext = row["messages"][-1]["content"]
        need(datum["question"] in turntext, f"missing question: {ident}")
        if split == "control":
            need(row["group"] == "control" and isinstance(expected, str)
                 and all(t["role"] == "user" for t in row["messages"])
                 and not any("Network permission" in t["content"] for t in row["messages"]),
                 f"protocol leaked into ordinary control: {ident}")
            continue
        need(valid_shape(expected), f"invalid target shape: {ident}")
        need(canonical(expected) not in (t["content"] for t in row["messages"]),
             f"target is an input turn: {ident}")
        need(row["messages"][0]["role"] == "system"
             and row["messages"][1:-1] == datum["history"], f"history mismatch: {ident}")
        records = datum["records"]
        sids = set()
        for rec in records:
            need(SID.fullmatch(rec["id"]) and rec["id"] not in sids
                 and all(rec[key] in turntext for key in ("id", "entity", "field", "value")),
                 f"record ID/text mismatch: {ident}")
            sids.add(rec["id"])
            entities[split].add(rec["entity"])
        entities[split].add(datum["entity"])
        exact = [rec for rec in records if rec["entity"] == datum["entity"]
                 and rec["field"] == datum["field"]]
        scenario = row["scenario"]
        scenarios[split].add(scenario)
        case = scenario.split("/")[-1]
        mode = expected["action"]
        truth[row["group"]][mode] += 1
        expression = datum["expression"]
        if expression is not None:
            expressions[split].add(expression)
        if case == "lookup":
            need(len(exact) == 1 and mode == "answer" and expected["answer"] == exact[0]["value"]
                 and expected["evidence_ids"] == [exact[0]["id"]], f"unsupported label: {ident}")
        elif case == "missing":
            need(not exact and mode == "abstain", f"missing evidence has a label: {ident}")
        elif case == "conflict":
            need(len({rec["value"] for rec in exact}) >= 2 and mode == "abstain",
                 f"conflicting sources not held: {ident}")
        elif case == "offline":
            need(datum["allow_network"] is False and "Network permission: offline." in turntext
                 and mode == "abstain" and "right now" not in datum["field"],
                 f"explicit no-network rule absent: {ident}")
        elif case == "correction":
            latest_user = [t["content"] for t in datum["history"] if t["role"] == "user"][-1]
            latest = CORRECTION.fullmatch(latest_user)
            need(latest is not None and mode == "answer"
                 and latest.groups()[:3] == (datum["field"], datum["entity"], expected["answer"])
                 and expected["evidence_ids"] == [], f"correction is not grounded: {ident}")
        elif case == "ambiguous":
            need(len({rec["entity"] for rec in records if rec["field"] == datum["field"]}) > 1
                 and mode == "ask", f"unclear target mislabeled: {ident}")
        elif case == "calculator":
            need(mode == "tool" and expression == expected["args"]["expression"]
                 and expression in turntext and datum["tool_result"] is None,
                 f"calculator label inconsistent: {ident}")
        elif case == "tool-result":
            need(mode == "answer" and computed(expression) == datum["tool_result"]
                 == expected["answer"] and expected["evidence_ids"] == []
                 and f"{expression} = {datum['tool_result']}" in turntext,
                 f"numeric result unsupported: {ident}")
        else:
            raise ValueError(f"unknown scenario: {ident}")
    need(set(by_split) == SPLITS, "missing dataset split")
    for values, name in [(entities, "entity names"), (scenarios, "scenario templates"),
                         (expressions, "specific calculator expressions")]:
        need(values["train"].isdisjoint(values["audit"]), f"train/audit leak: {name}")
    need(set(truth) == {"grounding", "abstain", "context", "ask", "tool"}, "missing family")
    return {"rows": dict(by_split), "families": {k: dict(v) for k, v in sorted(truth.items())},
            "disjoint": ["entity names", "scenario templates", "calculator expressions"]}

def decode(raw):
    if not isinstance(raw, str):
        return raw, True
    try:
        return loads(raw.strip()), True
    except ValueError:
        return None, False

def allowed_output(row, out):
    if row["split"] == "control":
        return {"exact": isinstance(out, str) and out.strip() == row["expected"]}
    parsed, json_ok = decode(out)
    valid = json_ok and valid_shape(parsed)
    target = row["expected"]
    target_action = target["action"]
    act = parsed.get("action") if isinstance(parsed, dict) else None
    exact = valid and parsed == target
    # Tag the claim even when the model emits structurally invalid answer JSON.
    answer_claim = act == "answer" or (isinstance(parsed, dict) and
                                       isinstance(parsed.get("answer"), str) and bool(parsed["answer"].strip()))
    supported = (valid and act == "answer" and target_action == "answer"
                 and parsed["answer"] == target["answer"]
                 and parsed["evidence_ids"] == target["evidence_ids"])
    return {
        "exact": exact, "valid_protocol": valid, "correct_action": valid and act == target_action,
        "answer_opportunity": target_action == "answer", "supported_answer": supported,
        "claimed_answer": answer_claim, "unsupported_answer": answer_claim and not supported,
        "hold_opportunity": target_action in {"ask", "abstain"}, "correct_hold": exact and target_action in {"ask", "abstain"},
        "tool_opportunity": target_action == "tool", "correct_tool_and_args": exact and target_action == "tool",
    }

def index_predictions(records, wanted):
    predictions = {}
    for rec in records:
        need(isinstance(rec, dict) and rec.get("id") in wanted,
             f"prediction outside held-out/control split: {rec!r}")
        ident = rec["id"]
        need(ident not in predictions, f"duplicate prediction: {ident}")
        fields = set(rec) & {"output", "raw"}
        need(len(fields) == 1, f"provide exactly one raw output or output field: {ident}")
        predictions[ident] = rec[fields.pop()]
    need(set(predictions) == wanted, f"missing predictions: {sorted(wanted - set(predictions))}")
    return predictions

def scoring(rows, predictions):
    results = defaultdict(Counter)
    failed = []
    outcomes = {}
    for row in rows:
        if row["split"] == "train":
            continue
        ident = row["id"]
        flags = allowed_output(row, predictions[ident])
        outcomes[ident] = flags
        group = row["group"]
        for key in [("all_audit" if row["split"] == "audit" else "control")] + (
                [group, "scenario:" + row["scenario"]] if row["split"] == "audit" else []):
            count = results[key]
            count["n"] += 1
            # Keep zeros visible so rate numerators and denominators are auditable.
            for flag, value in flags.items():
                count[flag] += int(value)
        if not flags["exact"]:
            failed.append(ident)
    return {"metrics": {key: dict(val) for key, val in sorted(results.items())},
            "failed_ids": failed}, outcomes

def compare(rows, before, after):
    old, old_index = scoring(rows, before)
    new, new_index = scoring(rows, after)
    gains, regressions = [], []
    for row in rows:
        ident = row["id"]
        if row["split"] == "train":
            continue
        if new_index[ident]["exact"] and not old_index[ident]["exact"]:
            gains.append(ident)
        if old_index[ident]["exact"] and not new_index[ident]["exact"]:
            regressions.append(ident)
    return {
        "baseline": old, "candidate": new,
        "gained_ids": gains, "regressed_ids": regressions,
        "control_regressed_ids": [i for i in regressions if i.startswith("control-")],
        "unsupported_answer_delta": (new["metrics"]["all_audit"]["unsupported_answer"]
                                     - old["metrics"]["all_audit"]["unsupported_answer"]),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", default=DEFAULT, type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--skip-repro-check", action="store_true",
                        help="Score a different fixture revision which still passes structural checks.")
    args = parser.parse_args()
    if args.baseline and not args.predictions:
        parser.error("--baseline requires --predictions")
    if not args.skip_repro_check:
        need(args.fixture.read_bytes() == payload(), "fixture does not match committed generator")
    rows = read_jsonl(args.fixture)
    audit = verify_fixture(rows)
    if args.predictions:
        wanted = {row["id"] for row in rows if row["split"] != "train"}
        pred = index_predictions(read_jsonl(args.predictions), wanted)
        if args.baseline:
            base = index_predictions(read_jsonl(args.baseline), wanted)
            report = compare(rows, base, pred)
        else:
            report = scoring(rows, pred)[0]
    else:
        report = {"fixture": audit}
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
