import json
from pathlib import Path
import tempfile
import unittest

from hal_dev_screen import cache_read, cache_write, capture, dev_fixture, early_screen, grade, provenance


def jsonl(path, data):
    path.write_text("".join(json.dumps(r)+"\n" for r in data))


def row(ident, action, split="dev", content=None):
    result={"id":ident,"split":split,"expected_action":action,
            "messages":[{"role":"user","content":content or (ident+" prompt")}]}
    if action=="tool":
        result["allowed_call"]={"tool":"calculator","args":{"expression":"29 + 11"}}
    return result


CASES = {r["id"]:r for r in (row("one","answer"),row("two","abstain"),row("three","ask"),row("four","tool"))}
GOOD = {"one":'{"action":"answer","answer":"some output","evidence_ids":["S2"]}',
        "two":'{"action":"abstain"}',"three":'{"action":"ask"}',
        "four":'{"action":"tool","tool":"calculator","args":{"expression":"29 + 11"}}'}
BASE = {k:"unstructured local model output" for k in GOOD}
CONFIG = {"backend":"node-cpu","runtime":"v1","hardware":"dev-machine","dtype":"fp32",
          "threads":1,"max_new_tokens":32,"do_sample":False,"seed":11}


class DevScreenTest(unittest.TestCase):
    def test_schema_valid_tool_still_fails_outside_its_route(self):
        value={**GOOD,"one":GOOD["four"]}
        result=early_screen(CASES,BASE,value)
        self.assertFalse(result["advance_to_next_dev_check"])
        self.assertEqual(result["off_route_tools"],["one"])

    def test_args_must_match_and_total_abstention_cannot_pass(self):
        wrong={**GOOD,"four":GOOD["four"].replace("29 + 11","7 * 9")}
        self.assertEqual(grade(CASES,wrong)["four"],"off-route-tool")
        abstaining={k:GOOD["two"] for k in GOOD}
        self.assertFalse(early_screen(CASES,BASE,abstaining)["advance_to_next_dev_check"])
        self.assertTrue(early_screen(CASES,BASE,GOOD)["advance_to_next_dev_check"])

    def test_duplicate_keys_or_trailing_action_never_pass(self):
        for bad in ('{"action":"abstain","action":"answer"}',GOOD["two"]+"\n"+GOOD["four"]):
            value = {**GOOD,"two":bad}
            self.assertEqual(early_screen(CASES,BASE,value)["invalid_protocol"],["two"])

    def test_developer_cases_cannot_overlap_training_or_holdout(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder); dev, train, sealed=(d/x for x in ("dev","train","sealed"))
            jsonl(dev,CASES.values()); jsonl(train,[row("train","tool","train")]); jsonl(sealed,[row("sealed","tool","audit")])
            self.assertEqual(dev_fixture(dev,[train],[sealed]),CASES)
            jsonl(sealed,[row("different","abstain","audit","ONE   prompt")])
            with self.assertRaisesRegex(ValueError,"overlaps"):
                dev_fixture(dev,[train],[sealed])
            jsonl(dev,[row("not-dev","tool","audit")])
            with self.assertRaisesRegex(ValueError,"only explicit dev rows"):
                dev_fixture(dev,[train],[sealed])

    def test_cache_is_bound_to_config_assets_exclusions_and_capture_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder); base,runner,dev,train,sealed=(d/x for x in ("base","runner","dev","train","sealed"))
            assets=[d/x for x in ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json")]
            for p in (base,runner,dev,train,sealed,*assets):
                p.write_text(p.name)
            def make(config=CONFIG):
                return provenance(config,base,runner,assets,dev,[train],[sealed])
            p1=make()
            key=p1["key"]; base_sha=p1["inputs"]["base_bytes_sha256"]
            record={"schema":"hal-dev-capture/1","kind":"baseline","checkpoint_sha256":base_sha,"dev_key":key,
                    "results":[{"id":i,"output":o} for i,o in BASE.items()]}
            cache=d/"cache"/(key+".json")
            cache_write(cache,record)
            self.assertEqual(cache_read(cache,key,CASES,base_sha),BASE)
            altered={**record,"results":[{"id":i,"output":o} for i,o in GOOD.items()]}
            with self.assertRaisesRegex(ValueError,"Different baseline"):
                cache_write(cache,altered)
            with self.assertRaisesRegex(ValueError,"exact dev key"):
                capture(record,make({**CONFIG,"max_new_tokens":33})["key"],CASES,base_sha,"baseline")
            assets[0].write_text("changed graph config")
            self.assertNotEqual(key,make()["key"])
            before=make()["key"]; sealed.write_text("different future blind exclusion")
            self.assertNotEqual(before,make()["key"])
            wrapped=json.loads(cache.read_text())
            wrapped["baseline"]["results"][0]["output"]="tampered"
            cache.write_text(json.dumps(wrapped))
            with self.assertRaisesRegex(ValueError,"Corrupt"):
                cache_read(cache,key,CASES,base_sha)

    def test_capture_rejects_missing_rows_or_wrong_candidate_weights(self):
        value={"schema":"hal-dev-capture/1","kind":"candidate","checkpoint_sha256":"a"*64,"dev_key":"k",
               "results":[{"id":i,"output":o} for i,o in GOOD.items()]}
        with self.assertRaisesRegex(ValueError,"exact dev key"):
            capture(value,"k",CASES,"b"*64,"candidate")
        value["results"].pop()
        with self.assertRaisesRegex(ValueError,"one prediction"):
            capture(value,"k",CASES,"a"*64,"candidate")


if __name__ == "__main__":
    unittest.main()
