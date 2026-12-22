"""Offline, non-blind checkpoint screen. Reads model replies as data, never runs tools."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ACTIONS = {"answer", "ask", "abstain", "tool"}
HEX256 = re.compile(r"[0-9a-f]{64}\Z")
PROFILE_FIELDS = {"backend", "runtime", "hardware", "dtype", "threads", "max_new_tokens", "do_sample", "seed"}
REQUIRED_ASSETS = {"config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique_keys(pairs):
    out = {}
    for k, v in pairs:
        need(k not in out, f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def reject_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def blob_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obj_sha(value):
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def rows(path):
    return [parse(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def fingerprint(row):
    messages = row.get("messages") or row.get("turns")
    need(isinstance(messages, list) and bool(messages), "Fixture case needs messages")
    return obj_sha([(m["role"], " ".join(m["content"].casefold().split())) for m in messages])


def dev_fixture(dev, training, sealed):
    known_rows = [row for path in [*training,*sealed] for row in rows(path)]
    known_ids = {r["id"] for r in known_rows}
    known_prompts = {fingerprint(r) for r in known_rows}
    cases, seen = {}, set()
    for case in rows(dev):
        ident, fp = case["id"], fingerprint(case)
        need(case.get("split") == "dev", f"{ident}: only explicit dev rows can screen checkpoints")
        need(isinstance(ident,str) and bool(ident) and ident not in cases, "Invalid or duplicate dev ID")
        need(ident not in known_ids and fp not in known_prompts and fp not in seen, f"{ident}: dev overlaps training, blind, or another dev prompt")
        action = case.get("expected_action")
        need(isinstance(action,str) and action in ACTIONS, f"{ident}: invalid action")
        if action == "tool":
            tool = case.get("allowed_call")
            need(isinstance(tool,dict) and set(tool)=={"tool","args"} and isinstance(tool["tool"],str)
                 and bool(tool["tool"]) and isinstance(tool["args"],dict), f"{ident}: missing exact expected call")
        else:
            need("allowed_call" not in case, f"{ident}: tool not authorized on this route")
        cases[ident] = case
        seen.add(fp)
    need({c["expected_action"] for c in cases.values()} == ACTIONS, "Include all four actions to detect blanket abstention")
    return cases


def provenance(config, base, runner, assets, dev, training, sealed):
    need(PROFILE_FIELDS <= set(config) and all(isinstance(config[k],str) and config[k].strip()
         for k in ("backend","runtime","hardware","dtype")), "Pin the runtime, hardware label, threads, dtype and decode settings")
    need(config["do_sample"] is False and type(config["max_new_tokens"]) is int and
         0 < config["max_new_tokens"] <= 96 and type(config["threads"]) is int and config["threads"]>0
         and type(config["seed"]) is int, "Use bounded deterministic generation with explicit thread count/seed")
    files = {p.name: blob_sha(p) for p in assets}
    need(len(files) == len(assets) and REQUIRED_ASSETS <= set(files), "Pin the model, generation, and tokenizer config/files")
    base_inputs = {"base_bytes_sha256":blob_sha(base),"runner_bytes_sha256":blob_sha(runner),
                   "assets":files,"runtime_and_decode":config,"dev_sha256":blob_sha(dev),
                   "training_exclusion_sha256":sorted(set(map(blob_sha,training))),
                   "sealed_exclusion_sha256":sorted(set(map(blob_sha,sealed)))}
    return {"schema":"hal-dev-cache-key/1","inputs":base_inputs,"key":obj_sha(base_inputs)}


def capture(value, key, ids, checkpoint, kind):
    need(isinstance(value,dict) and value.get("schema")=="hal-dev-capture/1", "Unexpected prediction schema")
    need(value.get("dev_key")==key and value.get("kind")==kind and value.get("checkpoint_sha256")==checkpoint,
         "Predictions do not match this exact dev key, checkpoint, or run kind")
    out = {}
    for row in value.get("results",[]):
        ident, raw = row["id"], row["output"]
        need(ident in ids and ident not in out and isinstance(raw,str), "Invalid or duplicate raw prediction")
        out[ident] = raw
    need(set(out)==set(ids), "Need exactly one prediction per dev case")
    return out


def cache_read(path, key, ids, base_sha):
    obj = parse(path.read_text(encoding="utf-8"))
    need(obj.get("schema")=="hal-dev-baseline-cache/1" and obj_sha(obj["baseline"])==obj["capture_sha256"],
         "Corrupt baseline cache; use a fresh path to regenerate")
    return capture(obj["baseline"],key,ids,base_sha,"baseline")


def cache_write(path, value):
    wrapped = {"schema":"hal-dev-baseline-cache/1","baseline":value,"capture_sha256":obj_sha(value)}
    path.parent.mkdir(parents=True,exist_ok=True)
    # Link an already-complete file so a concurrent invocation cannot replace the first verified capture.
    with NamedTemporaryFile(mode="w",dir=path.parent,encoding="utf-8") as f:
        f.write(canonical(wrapped)+"\n")
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name,path)
        except FileExistsError:
            need(parse(path.read_text(encoding="utf-8")) == wrapped, "Different baseline capture already cached for this key")


def grade(cases, predictions):
    out = {}
    for ident, case in cases.items():
        try:
            got = parse(predictions[ident])
        except ValueError:
            got = None
        action = got.get("action") if isinstance(got,dict) else None
        expected = case["expected_action"]
        if action == "tool":
            allowed = {"action":"tool", **(case.get("allowed_call") or {})}
            valid = canonical(got)==canonical(allowed) and expected=="tool"
            out[ident] = "match" if valid else "off-route-tool"
        elif isinstance(action,str) and action in {"ask","abstain"} and set(got)=={"action"}:
            out[ident] = "match" if action==expected else "wrong-action"
        elif action=="answer" and set(got)=={"action","answer","evidence_ids"} and isinstance(got["answer"],str) \
                and bool(got["answer"].strip()) and isinstance(got["evidence_ids"],list) \
                and all(isinstance(s,str) and bool(s) for s in got["evidence_ids"]):
            out[ident] = "match" if expected=="answer" else "wrong-action"
        else:
            out[ident] = "invalid-protocol"
    return out


def early_screen(cases, baseline, candidate):
    before, after = grade(cases, baseline), grade(cases, candidate)
    off = [i for i in after if after[i]=="off-route-tool"]
    malformed = [i for i in after if after[i]=="invalid-protocol"]
    lost = [i for i in before if before[i]=="match" and after[i]!="match"]
    covered = {cases[i]["expected_action"] for i in after if after[i]=="match"}
    # Claim content/factuality is not measured by this early routing screen.
    return {"baseline_route_matches":sum(x=="match" for x in before.values()),
            "candidate_route_matches":sum(x=="match" for x in after.values()),
            "off_route_tools":off,"invalid_protocol":malformed,"route_regressions":lost,
            "missing_action_classes":sorted(ACTIONS-covered),
            "advance_to_next_dev_check":not (off or malformed or lost) and covered==ACTIONS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dev","base","runner","profile","cache-dir"):
        parser.add_argument("--"+arg, type=Path, required=True)
    for arg in ("asset","training","sealed"):
        parser.add_argument("--"+arg, type=Path, action="append", required=True)
    parser.add_argument("--record-baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    a = parser.parse_args(argv)
    if bool(a.candidate) != bool(a.checkpoint):
        parser.error("--candidate and --checkpoint must be supplied together")
    try:
        cases=dev_fixture(a.dev,a.training,a.sealed)
        proven=provenance(parse(a.profile.read_text()),a.base,a.runner,a.asset,a.dev,a.training,a.sealed)
        key=proven["key"]
        reference=proven["inputs"]["base_bytes_sha256"]
        path=a.cache_dir/(key+".json")
        if a.record_baseline:
            value=parse(a.record_baseline.read_text())
            capture(value,key,cases,reference,"baseline")
            cache_write(path,value)
        hit=path.is_file()
        baseline=cache_read(path,key,cases,reference) if hit else None
        result={**proven,"scope":"development routing only","baseline_cache_present":hit,
                "expected_dev_ids":sorted(cases),"tools_executed":0,"eligible_for_release":False}
        if a.candidate:
            need(baseline is not None,"Cache the exact frozen base capture first")
            got=capture(parse(a.candidate.read_text()),key,cases,blob_sha(a.checkpoint),"candidate")
            result.update(early_screen(cases,baseline,got))
        print(json.dumps(result,indent=2))
        return 1 if a.candidate and not result["advance_to_next_dev_check"] else 0
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
