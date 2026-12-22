"""Read-only preflight for a separately reviewed HAL weight promotion."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

from core_quality_gate import cases_from, compare as compare_text, normalized, report as text_report
from image_weight_gate import evaluate as compare_images


POLICY = {
    "text": ("transformers-wasm-q4", {"model", "tokenizer", "config"},
             {"ordinary-chat", "grounding", "code", "tool-policy", "no-web"}),
    "image": ("ort-webgpu-f16", {"unet", "clip", "vae", "tokenizer", "scheduler"},
              {"native-render", "prompt-contract", "cancel-retry", "export"}),
}
DEVICES = {"desktop-chromium", "iphone-safari"}
SAFETENSOR_BYTES = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
V2_ADAPTER_SHA = "7af897177ee31d5762071398ded76bbd0048441a3fb3a7e883a94e861330b3ef"
V2_FIXTURE_SHA = "848027e728b1f4526db5577e38f669715bd4cdb469aeff072385c5f63f294bbd"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value, size=64):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{"+str(size)+"}", value)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checked_file(root, ref):
    rel = Path(ref["path"])
    need(not rel.is_absolute() and ".." not in rel.parts, "Evidence must be inside its local bundle")
    path = (root / rel).resolve(strict=True)
    need(path.is_relative_to(root) and path.is_file(), "Evidence must be a local regular file inside its bundle")
    need(type(ref["bytes"]) is int and 0 < ref["bytes"] == path.stat().st_size
         and digest(ref["sha256"]), f"Missing or wrong byte identity: {rel}")
    with path.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == ref["sha256"], f"Wrong file digest: {rel}")
    return path


def read(root, ref):
    need(type(ref["bytes"]) is int and ref["bytes"] < 32 * (1 << 20), "Oversized JSON evidence")
    return json.loads(checked_file(root, ref).read_text())


def weight_tensors(path):
    """Hash real named float tensors, ignoring metadata and physical ordering."""
    total = path.stat().st_size
    with path.open("rb") as f:
        header_bytes = int.from_bytes(f.read(8), "little")
        need(2 <= header_bytes <= min(8_000_000, total - 8), "Invalid safetensors header")
        data_start = 8 + header_bytes
        index = json.loads(f.read(header_bytes))
        index.pop("__metadata__", None)
        schema, fingerprints, spans = {}, {}, []
        need(bool(index), "Merged checkpoint has no tensors")
        for name, info in index.items():
            dtype, shape, (start, end) = info["dtype"], info["shape"], info["data_offsets"]
            need(dtype in SAFETENSOR_BYTES and all(type(n) is int and n > 0 for n in shape)
                 and type(start) is type(end) is int
                 and 0 <= start < end <= total - data_start
                 and end - start == math.prod(shape) * SAFETENSOR_BYTES[dtype], "Invalid or unmatched float tensor")
            schema[name] = (dtype, shape)
            spans.append((start, end))
            f.seek(data_start + start)
            h, remaining = hashlib.sha256(), end - start
            while remaining:
                block = f.read(min(1 << 20, remaining))
                need(bool(block), "Truncated tensor")
                h.update(block)
                remaining -= len(block)
            fingerprints[name] = h.hexdigest()
        offset = 0
        for start, end in sorted(spans):
            need(start == offset, "Tensor offsets overlap or leave unverified bytes")
            offset = end
        need(offset == total - data_start, "Unverified tensor bytes after the checkpoint")
        return schema, fingerprints


def package(root, rows, roles):
    by_name = {}
    for item in rows:
        name, role = item["name"], item["role"]
        path = Path(name)
        need(name == path.as_posix() and not path.is_absolute() and ".." not in path.parts
             and name not in by_name and role in roles, "Invalid/duplicate runtime package entry")
        checked_file(root, item)
        by_name[name] = (role, item["bytes"], item["sha256"])
    need({v[0] for v in by_name.values()} == roles, "Runtime package is missing a required component")
    return by_name, hashlib.sha256(encoded(by_name)).hexdigest()


def utc(text):
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    need(dt.utcoffset() is not None and dt.utcoffset().total_seconds() == 0, "Evidence timestamp must be UTC")
    return dt


def ids(values):
    need(type(values) is list and all(isinstance(x, str) and bool(x.strip()) for x in values)
         and len(set(values)) == len(values), "Missing or duplicate case IDs")
    return set(values)


def device_pair(item, lane, runtime, hashes, freeze, checks):
    need(item.get("schema") == "hal-physical-device-run/1" and item.get("lane") == lane
         and item.get("physical_device") is True and item.get("mocked") is False
         and item.get("runtime") == runtime and item.get("device") in DEVICES
         and bool(item.get("browser_version")) and bool(item.get("hardware"))
         and item.get("app_commit") == freeze["app_commit"]
         and item.get("fixture_sha256") == freeze["fixture_sha256"], "Missing matching physical-device/runtime proof")
    trials = []
    for variant, expected in zip(("baseline", "candidate"), hashes):
        row = item[variant]
        need(row.get("loaded_package_sha256") == expected and row.get("route") == runtime
             and row.get("crashes") == 0 and row.get("critical_failures") == 0
             and set(row["checks"]) == checks and all(v is True for v in row["checks"].values()),
             f"{variant}: wrong runtime route, incomplete workflow, or critical failure")
        measured = [row[k] for k in ("cold_ms", "warm_p95_ms", "peak_memory_bytes", "transfer_bytes")]
        need(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in measured)
             and all(type(row[k]) is int and row[k] >= 3 for k in ("cold_samples", "warm_samples")),
             f"{variant}: cold, warm, memory and transfer measurements required")
        trials.append(measured)
    need(all(new <= old for old, new in zip(*trials)), f"{item['device']}: device performance regressed")
    return item["device"]


def check(root, spec):
    lane = spec["lane"]
    need(spec["schema"] == "hal-model-promotion/1" and lane in POLICY, "Unknown promotion schema or lane")
    runtime, roles, device_checks = POLICY[lane]
    weight_role = "model" if lane == "text" else "unet"
    foundation = spec["foundation"]
    need(isinstance(foundation["id"], str) and "/" in foundation["id"]
         and digest(foundation["revision"], 40), "Foundation must have an immutable checkpoint revision")
    rights = read(root, spec["rights"])
    need(rights.get("foundation") == foundation and rights.get("redistribution_cleared") is True
         and rights.get("training_data_cleared") is True and rights.get("license_notice"), "Model/data rights not cleared")

    freeze = read(root, spec["freeze"])
    run = read(root, spec["training"])
    fixture = checked_file(root, spec["fixture"])
    ledger_sha = spec["training_ledger"]["sha256"]
    ledger = read(root, spec["training_ledger"])
    train_ids = ids([row["id"] for row in ledger])
    train_stimuli = {row["stimulus_sha256"] for row in ledger}
    need(all(digest(h) for h in train_stimuli), "Training prompt/subject fingerprints required")
    need(train_ids and rights.get("training_ledger_sha256") == ledger_sha
         and freeze.get("fixture_sha256") == spec["fixture"]["sha256"]
         and freeze.get("training_ledger_sha256") == ledger_sha and digest(freeze.get("app_commit"), 40)
         and freeze.get("independent_reviewer") and run.get("operator")
         and freeze["independent_reviewer"] != run["operator"]
         and utc(freeze["frozen_at"]) < utc(run["started_at"]) < utc(run["finished_at"]),
         "Held-out suite / runtime / data not frozen independently before training")
    need(run.get("foundation") == foundation and run.get("freeze_sha256") == spec["freeze"]["sha256"]
         and run.get("training_ledger_sha256") == ledger_sha
         and digest(run.get("code_commit"), 40)
         and run.get("method") in {"lora", "finetune"}
         and type(run.get("optimizer_steps")) is int and run["optimizer_steps"] > 0,
         "No pinned training lineage and positive optimizer steps")

    names, packages, reports = ("baseline", "candidate"), {}, {}
    for name in names:
        artifact = spec[name]
        merged = artifact["merged"]
        need(run.get(name+"_merged_sha256") == merged["sha256"], f"{name}: merged file not bound to training lineage")
        packages[name] = package(root, artifact["browser_files"], roles)
        schema, weights = weight_tensors(checked_file(root, merged))
        reports[name] = read(root, artifact["export_receipt"])
        proof = reports[name]
        need(proof.get("merged_sha256") == merged["sha256"] and proof.get("package_sha256") == packages[name][1]
             and proof.get("runtime") == runtime and digest(proof.get("exporter_sha256"))
             and digest(proof.get("logical_initializer_sha256")), f"{name}: unbound or missing exporter evidence")
        if name == "baseline":
            baseline_schema, baseline_weights = schema, weights
        else:
            need(schema == baseline_schema, "Compare matched float tensor names, shapes and dtypes before quantizing")
            need(weights != baseline_weights, "No learned tensor change: unchanged/repacked weights are not a candidate")
    bp, cp = (packages[name][0] for name in names)
    hashes = [packages[name][1] for name in names]
    need(freeze.get("reference_package_sha256") == hashes[0]
         and freeze.get("reference_merged_sha256") == spec["baseline"]["merged"]["sha256"],
         "Compared baseline is not the preregistered current default")
    need(set(bp) == set(cp) and all(bp[k][0] == cp[k][0] for k in bp), "Browser package layout did not match")
    need(all(bp[k] == cp[k] for k in bp if bp[k][0] != weight_role), "A frozen browser component changed")
    need(any(bp[k] != cp[k] for k in bp if bp[k][0] == weight_role)
         and reports["baseline"]["logical_initializer_sha256"] != reports["candidate"]["logical_initializer_sha256"]
         and reports["baseline"]["exporter_sha256"] == reports["candidate"]["exporter_sha256"],
         "Export is unchanged, a metadata-only repack, or not a matched export")

    evals = read(root, spec["comparison"])
    need(evals.get("lane") == lane and evals.get("freeze_sha256") == spec["freeze"]["sha256"]
         and evals.get("packages") == dict(zip(names, hashes)), "Comparison does not match the frozen exact packages")
    if lane == "text":
        cases, digest_fixture = cases_from(fixture)
        stimuli = {hashlib.sha256(encoded([[t["role"], normalized(t["content"])] for t in c["turns"]])).hexdigest() for c in cases}
        need(not train_ids.intersection(c["id"] for c in cases) and not train_stimuli.intersection(stimuli),
             "Training and held-out cases or prompts overlap")
        limits = {("selection", False): 6, ("audit", False): 10, ("selection", True): 5, ("audit", True): 5}
        need(all(sum(c["split"] == split and (c["family"] == "route") == route for c in cases) >= n
                 for (split, route), n in limits.items()), "Frozen Core suite is smaller than the current HAL coverage floor")
        need(isinstance(freeze.get("inference_runtime"), dict) and freeze["inference_runtime"],
             "Missing frozen inference settings")
        rows = []
        for name in names:
            raw = evals[name]
            expected_graphs = {(sha, n) for role, n, sha in packages[name][0].values() if role == weight_role}
            need(raw.get("kind") == "inference" and (raw["checkpoint"]["graph_sha256"], raw["checkpoint"]["bytes"]) in expected_graphs
                 and raw["checkpoint"]["id"] == foundation["id"] and raw["checkpoint"]["revision"] == foundation["revision"]
                 and raw.get("runtime") == freeze["inference_runtime"], "Text results must come from the matched exported weights")
            rows.append(text_report(cases, raw, digest_fixture))
            route_run = evals["routes"][name]
            need(route_run.get("kind") == "browser-route" and route_run.get("app_commit") == freeze["app_commit"],
                 "Missing or mismatched browser planning run")
            route_scores = text_report(cases, route_run, digest_fixture)
            if name == "candidate":
                need(all(row["pass"] for row in route_scores["cases"]), "Candidate failed the frozen browser route suite")
        result = compare_text(*rows)
        need(result["behavior_gate"]["eligible"] and all(rows[1]["paraphrase_groups"].values()),
             "Text did not improve selection and pass every audit without regression: "
             +", ".join(result["behavior_gate"]["regressions"]))
    else:
        image_spec = json.loads(fixture.read_text())
        reference = json.loads(Path(__file__).with_name("image_benchmark.json").read_text())
        case_ids = ids([c["id"] for c in image_spec["cases"]])
        stimuli = {hashlib.sha256(encoded(normalized(c["prompt"]))).hexdigest() for c in image_spec["cases"]}
        need(not train_ids.intersection(case_ids) and not train_stimuli.intersection(stimuli)
             and len(case_ids) >= len(reference["cases"]) and image_spec["rubric"] == reference["rubric"]
             and len(set(image_spec["seeds"])) == len(image_spec["seeds"]) and len(image_spec["seeds"]) >= 3
             and all(type(s) is int for s in image_spec["seeds"]) and image_spec["resolution"] == 512
             and evals.get("blind_human_review") is True,
             "Image review requires fresh matched subjects, blind scores and at least three seeds at native resolution")
        need(all(type(v) in (int, float) for name in names for scores in evals[name].values() for v in scores.values()),
             "Image rubric scores must be numeric, not pass flags")
        result = compare_images(image_spec, evals)
        losses = [k for k, old in evals["baseline"].items()
                  if any(evals["candidate"][k][metric] < score for metric, score in old.items())]
        need(result["quality_gate"] and not losses, "Image gate found no gain or a paired rubric regression: "+", ".join(losses))
    devices = [device_pair(read(root, ref), lane, runtime, hashes, freeze, device_checks) for ref in spec["devices"]]
    need(len(devices) == len(DEVICES) and set(devices) == DEVICES, "Need both desktop Chromium and physical iPhone Safari")
    return {"status": "manual-review-only", "may_change_default": False, "lane": lane,
            "candidate_package_sha256": hashes[1], "devices": sorted(devices), "comparison": result}


def inspect_v2(archive):
    """Read the original pilot artifact; it can never stand in for release proof."""
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("run/manifest.json"))
        need(manifest["schema"] == "hal-grounded-action-v2/1"
             and manifest["adapter_sha256"] == V2_ADAPTER_SHA, "Not the preserved V2 pilot")
        with bundle.open("run/adapter/adapter_model.safetensors") as payload:
            need(hashlib.file_digest(payload, "sha256").hexdigest() == V2_ADAPTER_SHA, "V2 adapter digest mismatch")
        data = bundle.read("fixture/fixtures/grounding-tool-v2.jsonl")
        need(hashlib.sha256(data).hexdigest() == manifest["v2_fixture_sha256"] == V2_FIXTURE_SHA, "Wrong V2 held-out suite")
        truth = {r["id"]: r for r in map(json.loads, data.splitlines()) if r["split"] != "train"}
        results = json.loads(bundle.read("run/raw-results.json"))
        audited = {}
        for cohort in ("baseline", "v1", "v2"):
            members = results[cohort]
            need(ids([m["id"] for m in members]) == set(truth)
                 and all(type(m["exact"]) is bool and m["expected"] == truth[m["id"]]["expected"] for m in members),
                 "Incomplete/mismatched V2 paired capture")
            audited[cohort] = {r["id"]: r for r in members}
        regressions = sorted(k for k in truth if audited["v1"][k]["exact"] and not audited["v2"][k]["exact"])
        forbidden = {k for k, f in truth.items() if f["split"] == "audit" and f["expected"]["action"] != "tool"}
        wrong = []
        for case in sorted(forbidden):
            try:
                obj = json.loads(audited["v2"][case]["actual"])
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict) and obj.get("action") == "tool":
                wrong.append(case)
        return {"status": "blocked", "may_change_default": False, "candidate": "grounded-adapter-v2",
                "verified_adapter_sha256": V2_ADAPTER_SHA, "strict_regressions_against_v1": regressions,
                "wrong_tool_proposals": len(wrong), "no_tool_cases": len(forbidden),
                "wrong_direct_source_tool_proposals": sum(truth[k]["scenario"] == "fieldnote/direct" for k in wrong),
                "blockers": ["V1 held-out regressions", "Tools proposed where sufficient evidence or no permission exists",
                             "Adapter-only native CPU experiment; no verified merged/browser export or physical-device proof"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--manifest", type=Path)
    options.add_argument("--v2-pilot", type=Path)
    args = p.parse_args()
    try:
        if args.v2_pilot:
            out = inspect_v2(args.v2_pilot)
        else:
            manifest = args.manifest.resolve(strict=True)
            out = check(manifest.parent, json.loads(manifest.read_text()))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError, BadZipFile) as e:
        out = {"status": "blocked", "may_change_default": False, "blockers": [str(e)]}
    print(json.dumps(out, indent=2))
    return int(out["status"] == "blocked")


if __name__ == "__main__":
    sys.exit(main())
