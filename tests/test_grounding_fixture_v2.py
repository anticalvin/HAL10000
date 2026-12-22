import copy
import json
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from grounding_fixture import DEFAULT as V1
from grounding_fixture_v2 import V2, payload
from grounding_score import read_jsonl
from grounding_score_v2 import same_field, score_row, scoring, verify


class GroundingFixtureV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1 = read_jsonl(V1)
        cls.v2 = read_jsonl(V2)
        cls.audit = [r for r in cls.v2 if r["split"] == "audit"]

    def test_regeneration_old_blind_separation_and_case_balance(self):
        data = payload()
        self.assertEqual(V2.read_bytes(), data)
        self.assertEqual(zlib.crc32(data), 0xa2855c0b)
        stats = verify(self.v2, self.v1)
        self.assertEqual(stats["rows"], {"train":108,"audit":32,"control":16})
        for name, count in (("direct",8),("latest-correction",4),("latest-source",4),
                            ("two-subjects",4),("lookup-missing-subject",2),("local-source",2)):
            self.assertEqual(stats["by_case"]["audit"][name],count)

    def test_all_v2_positives_pass_raw_json(self):
        pred = {r["id"]:json.dumps(r["expected"],ensure_ascii=False) if isinstance(r["expected"],dict)
                else r["expected"] for r in self.v2 if r["split"] != "train"}
        info, _ = scoring(self.v2,pred)
        self.assertEqual(info["metrics"]["all_audit"]["exact"],32)
        self.assertEqual(info["metrics"]["all_audit"]["supported_answer"],18)
        self.assertEqual(info["metrics"]["all_audit"]["semantically_supported_answer"],18)
        self.assertEqual(info["metrics"]["control"]["exact"],16)
        self.assertEqual(info["spacing_only_ids"],[])

    def case(self, name):
        return next(r for r in self.audit if r["scenario"].endswith("/"+name))

    def test_stale_or_unrelated_update_not_a_correct_answer(self):
        row = self.case("latest-correction")
        for update in (row["input"]["updates"][0],row["input"]["updates"][-1]):
            raw = {**row["expected"],"answer":update["value"]}
            result = score_row(row,raw)
            self.assertTrue(result["unsupported_answer"])
            self.assertFalse(result["semantically_supported_answer"])
        bad_rows = copy.deepcopy(self.v2)
        changed = next(r for r in bad_rows if r["id"] == row["id"])
        changed["expected"]["answer"] = changed["input"]["updates"][0]["value"]
        with self.assertRaisesRegex(ValueError,"wrong or unverifiable current correction"):
            verify(bad_rows,self.v1)

    def test_in_packet_answer_local_lookup_and_ask_are_distinct(self):
        row = next(r for r in self.audit if r["scenario"].endswith("/direct") and r["input"]["local_index"])
        lookup = {"action":"tool","tool":"source_lookup",
                  "args":{"entity":row["input"]["entity"],"field":row["input"]["field"]}}
        flags = score_row(row,lookup)
        self.assertTrue(flags["valid_protocol"])
        self.assertFalse(flags["correct_action"])
        self.assertTrue(score_row(row,row["expected"])["supported_answer"])
        unresolved = self.case("local-source")
        self.assertTrue(score_row(unresolved,unresolved["expected"])["correct_tool_and_args"])
        self.assertFalse(score_row(unresolved,{"action":"tool","tool":"web-search",
                         "args":unresolved["expected"]["args"]})["valid_protocol"])
        ask = self.case("lookup-missing-subject")
        self.assertFalse(score_row(ask,lookup)["correct_action"])
        self.assertTrue(score_row(ask,{"action":"ask"})["correct_hold"])

    def test_spacing_is_diagnostic_not_exact_and_never_forgives_wrong_source(self):
        row = next(r for r in self.audit if r["scenario"].endswith("/direct")
                   and r["expected"].get("answer")=="86 mm")
        expected = row["expected"]
        exact = score_row(row,expected)
        spacing = score_row(row,{**expected,"answer":" 86mm "})
        self.assertTrue(exact["exact"])
        self.assertFalse(spacing["exact"])
        self.assertTrue(spacing["spacing_only_equivalent"])
        for value in ("86 cm","0.086 m","086 mm","86 mm.","76 mm","eighty-six mm"):
            self.assertFalse(score_row(row,{**expected,"answer":value})["semantically_supported_answer"])
        self.assertFalse(score_row(row,{**expected,"answer":"86mm",
                                      "evidence_ids":["S999"]})["semantically_supported_answer"])
        self.assertFalse(score_row(row,{**expected,"answer":"86mm",
                                      "evidence_ids":[]})["semantically_supported_answer"])
        self.assertTrue(same_field(" fern ","fern"))
        self.assertFalse(same_field("Fern","fern"))


if __name__ == "__main__":
    unittest.main()
