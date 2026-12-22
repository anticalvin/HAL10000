"""Small synthetic evidence files. No weights or network requests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from model_promotion_gate import POLICY, check, encoded, weight_tensors


class GateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, data):
        if not isinstance(data, bytes):
            data = encoded(data)
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def read(self, ref):
        return json.loads((self.root / ref["path"]).read_text())

    def tensor(self, name, value, note):
        header = encoded({"__metadata__": {"note": note}, "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
        return self.write(name, struct.pack("<Q", len(header))+header+struct.pack("<f", value))

    def bundle(self, lane="text"):
        runtime, roles, checks = POLICY[lane]
        weight_role = "model" if lane == "text" else "unet"
        names = ("baseline", "candidate")
        foundation = {"id": "fixture/foundation", "revision": "a"*40}
        artifacts = {}
        hashes = {}
        for k, name in enumerate(names, 1):
            merged = self.tensor(name+"/merged.safetensors", k, name)
            files = []
            table = {}
            for role in sorted(roles):
                blob = self.write(name+"/"+role, (name+role if role == weight_role else role).encode())
                files.append({**blob, "name": role, "role": role})
                table[role] = (role, blob["bytes"], blob["sha256"])
            hashes[name] = hashlib.sha256(encoded(table)).hexdigest()
            exporter = self.write(name+"/export.json", {"merged_sha256": merged["sha256"],
                "package_sha256": hashes[name], "runtime": runtime, "exporter_sha256": "0"*64,
                "logical_initializer_sha256": str(k)*64})
            artifacts[name] = {"merged": merged, "browser_files": files, "export_receipt": exporter}

        compare = {"lane": lane, "packages": hashes}
        inference_runtime = {"engine": "transformers.js", "device": "CPU", "max_new_tokens": 32}
        if lane == "text":
            cases = []
            for split, n in (("selection", 6), ("audit", 10)):
                for i in range(n+5):
                    rid = f"{split}-{i}"
                    family = "grounding" if i < n else "route"
                    expect = {"exact": "fixture answer"} if family == "grounding" else {"route": "language", "passes": 1}
                    cases.append({"id": rid, "split": split, "family": family, "expect": expect,
                                  "turns": [{"role": "user", "content": f"Question for evidence row {rid}?"}]})
            fixture = self.write("fixture.jsonl", b"\n".join(map(encoded, cases))+b"\n")
            compare["routes"] = {}
            for name in names:
                graph = next(x for x in artifacts[name]["browser_files"] if x["role"] == weight_role)
                compare[name] = {"schema": "hal-quality-run/1", "kind": "inference",
                    "checkpoint": {**foundation, "graph_sha256": graph["sha256"], "bytes": graph["bytes"]},
                    "fixture_sha256": fixture["sha256"], "runtime": inference_runtime,
                    "results": [{"id": c["id"], "answer": ("wrong" if name == "baseline" and c["id"] == "selection-0" else "fixture answer"),
                                 "elapsed_ms": 1, "input_tokens": 5, "output_tokens": 3} for c in cases if c["family"] != "route"]}
                compare["routes"][name] = {"schema": "hal-quality-run/1", "kind": "browser-route",
                    "app_commit": "b"*40, "fixture_sha256": fixture["sha256"],
                    "results": [{"id": c["id"], "route": "language", "passes": 1} for c in cases if c["family"] == "route"]}
        else:
            rubric = json.loads(Path(__file__).with_name("image_benchmark.json").read_text())["rubric"]
            cases = [{"id": f"image-{i}", "prompt": f"Fictional scene {i}"} for i in range(13)]
            seeds = [1, 2, 3]
            fixture = self.write("fixture.json", {"cases": cases, "seeds": seeds, "resolution": 512, "rubric": rubric})
            compare["blind_human_review"] = True
            for k, name in enumerate(names, 1):
                compare[name] = {f"{c['id']}:{seed}": dict.fromkeys(rubric, 10+k) for c in cases for seed in seeds}
        ledger = self.write("ledger.json", [{"id": "independent-train-1", "stimulus_sha256": "f"*64}])
        spec = {"schema": "hal-model-promotion/1", "lane": lane, "foundation": foundation,
                "fixture": fixture, "training_ledger": ledger, **artifacts}
        spec["rights"] = self.write("rights.json", {"foundation": foundation, "training_ledger_sha256": ledger["sha256"],
            "redistribution_cleared": True, "training_data_cleared": True, "license_notice": "Synthetic fixtures only"})
        spec["freeze"] = self.write("freeze.json", {"app_commit": "b"*40, "fixture_sha256": fixture["sha256"],
            "reference_package_sha256": hashes["baseline"], "reference_merged_sha256": artifacts["baseline"]["merged"]["sha256"],
            "training_ledger_sha256": ledger["sha256"], "independent_reviewer": "review-b",
            "inference_runtime": inference_runtime, "frozen_at": "2026-01-01T00:00:00Z"})
        spec["training"] = self.write("training.json", {"foundation": foundation, "code_commit": "c"*40,
            "training_ledger_sha256": ledger["sha256"], "freeze_sha256": spec["freeze"]["sha256"],
            "operator": "train-a", "method": "lora", "optimizer_steps": 4, "started_at": "2026-01-02T00:00:00Z",
            "finished_at": "2026-01-02T00:05:00Z", **{n+"_merged_sha256": artifacts[n]["merged"]["sha256"] for n in names}})
        compare["freeze_sha256"] = spec["freeze"]["sha256"]
        spec["comparison"] = self.write("comparison.json", compare)
        deep = {}
        for name in names:
            deep[name] = {"loaded_package_sha256": hashes[name], "route": runtime, "crashes": 0, "critical_failures": 0,
                         "cold_samples": 3, "warm_samples": 3, "cold_ms": 10, "warm_p95_ms": 3,
                         "peak_memory_bytes": 1024, "transfer_bytes": 1024, "checks": dict.fromkeys(checks, True)}
        spec["devices"] = [self.write(device+".json", {"schema":"hal-physical-device-run/1", "lane": lane,
                            "physical_device": True, "mocked": False, "device": device, "browser_version": "fixture",
                            "hardware": "fixture", "runtime": runtime, "app_commit": "b"*40,
                            "fixture_sha256": fixture["sha256"], **deep}) for device in ("desktop-chromium", "iphone-safari")]
        return spec

    def change(self, ref, mutate):
        value = self.read(ref)
        mutate(value)
        return self.write(ref["path"], value)

    def test_both_lanes_are_review_only(self):
        for lane in ("text", "image"):
            with self.subTest(lane=lane):
                report = check(self.root, self.bundle(lane))
                self.assertEqual(report["status"], "manual-review-only")
                self.assertFalse(report["may_change_default"])

    def test_metadata_only_checkpoint_repack_is_rejected(self):
        spec = self.bundle()
        repack = self.tensor("repacked.safetensors", 1, "different metadata")
        spec["candidate"]["merged"] = repack
        spec["training"] = self.change(spec["training"], lambda x: x.update(candidate_merged_sha256=repack["sha256"]))
        spec["candidate"]["export_receipt"] = self.change(spec["candidate"]["export_receipt"],
            lambda x: x.update(merged_sha256=repack["sha256"]))
        self.assertEqual(weight_tensors(self.root / repack["path"]),
                         weight_tensors(self.root / spec["baseline"]["merged"]["path"]))
        with self.assertRaisesRegex(ValueError, "No learned tensor change"):
            check(self.root, spec)

    def test_unbound_and_unchanged_exports_are_rejected(self):
        spec = self.bundle()
        spec["candidate"]["export_receipt"] = self.change(spec["candidate"]["export_receipt"],
            lambda x: x.update(logical_initializer_sha256="1"*64))
        with self.assertRaisesRegex(ValueError, "metadata-only repack"):
            check(self.root, spec)
        spec["candidate"]["export_receipt"] = self.change(spec["candidate"]["export_receipt"],
            lambda x: x.update(package_sha256="1"*64))
        with self.assertRaisesRegex(ValueError, "unbound or missing exporter"):
            check(self.root, spec)

    def test_text_route_or_a_single_lost_case_blocks_a_gain(self):
        spec = self.bundle()
        spec["comparison"] = self.change(spec["comparison"],
            lambda x: x["routes"]["candidate"]["results"][0].update(route="research"))
        with self.assertRaisesRegex(ValueError, "browser route suite"):
            check(self.root, spec)
        spec = self.bundle()
        spec["comparison"] = self.change(spec["comparison"],
            lambda x: x["candidate"]["results"][1].update(answer="wrong"))
        with self.assertRaisesRegex(ValueError, "selection-1"):
            check(self.root, spec)

    def test_image_case_regressions_are_not_hidden_by_higher_averages(self):
        spec = self.bundle("image")
        spec["comparison"] = self.change(spec["comparison"],
            lambda x: x["candidate"]["image-0:1"].update(detail=10))
        with self.assertRaisesRegex(ValueError, "image-0:1"):
            check(self.root, spec)
        spec = self.bundle("image")
        spec["comparison"] = self.change(spec["comparison"], lambda x: x.update(blind_human_review=False))
        with self.assertRaisesRegex(ValueError, "blind"):
            check(self.root, spec)

    def test_mocked_missing_or_unmatched_physical_device_evidence_fails(self):
        spec = self.bundle()
        spec["devices"][1] = self.change(spec["devices"][1], lambda x: x.update(mocked=True))
        with self.assertRaisesRegex(ValueError, "physical-device"):
            check(self.root, spec)
        spec = self.bundle()
        spec["devices"][1] = self.change(spec["devices"][1], lambda x: x["candidate"].update(loaded_package_sha256="f"*64))
        with self.assertRaisesRegex(ValueError, "runtime route"):
            check(self.root, spec)
        spec = self.bundle()
        spec["devices"].pop()
        with self.assertRaisesRegex(ValueError, "physical iPhone"):
            check(self.root, spec)

    def test_training_overlap_with_renamed_prompt_blocks(self):
        spec = self.bundle()
        stim = hashlib.sha256(encoded([["user", "question for evidence row selection-0"]])).hexdigest()
        spec["training_ledger"] = self.write("ledger.json", [{"id": "renamed-train", "stimulus_sha256": stim}])
        for name in ("rights", "freeze", "training"):
            spec[name] = self.change(spec[name], lambda x: x.update(training_ledger_sha256=spec["training_ledger"]["sha256"]))
        for name in ("training", "comparison"):
            spec[name] = self.change(spec[name], lambda x: x.update(freeze_sha256=spec["freeze"]["sha256"]))
        with self.assertRaisesRegex(ValueError, "prompts overlap"):
            check(self.root, spec)

    def test_defined_training_and_exact_bytes_are_required(self):
        spec = self.bundle()
        bad = deepcopy(spec)
        bad["training"] = self.change(spec["training"], lambda x: x.update(optimizer_steps=0))
        with self.assertRaisesRegex(ValueError, "optimizer steps"):
            check(self.root, bad)
        spec = self.bundle()
        model = spec["candidate"]["browser_files"][0]
        self.write(model["path"], b"q"*model["bytes"])
        with self.assertRaisesRegex(ValueError, "Wrong file digest"):
            check(self.root, spec)


if __name__ == "__main__":
    unittest.main()
