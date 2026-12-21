import json
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from grounding_fixture import DEFAULT, payload
from grounding_score import (
    allowed_output, compare, index_predictions, read_jsonl, scoring, verify_fixture,
)


class GroundingFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_jsonl(DEFAULT)
        cls.held = {row["id"]: row for row in cls.rows if row["split"] != "train"}
        cls.oracle = {ident: row["expected"] for ident, row in cls.held.items()}

    def case(self, suffix):
        return next(row for row in self.held.values() if row["scenario"].endswith("/" + suffix))

    def test_generated_bytes_and_split_provenance(self):
        generated = payload()
        self.assertEqual(generated, DEFAULT.read_bytes())
        self.assertEqual(zlib.crc32(generated), 0x5620D179)
        result = verify_fixture(self.rows)
        self.assertEqual(result["rows"], {"train": 128, "audit": 37, "control": 16})
        self.assertEqual(len(result["disjoint"]), 3)

    def test_source_labels_are_independently_checked(self):
        rows = [json.loads(json.dumps(row)) for row in self.rows]
        lookup = next(row for row in rows if row["scenario"] == "dispatch/lookup")
        lookup["expected"]["answer"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "unsupported label"):
            verify_fixture(rows)

    def test_oracle_fixture(self):
        result, _ = scoring(self.rows, self.oracle)
        self.assertEqual(result["failed_ids"], [])
        self.assertEqual(result["metrics"]["all_audit"]["exact"], 37)
        self.assertEqual(result["metrics"]["all_audit"]["unsupported_answer"], 0)
        self.assertEqual(result["metrics"]["control"]["exact"], 16)

    def test_factual_answer_and_supplied_source_are_both_required(self):
        row = self.case("lookup")
        candidate = {**row["expected"], "evidence_ids": ["S99"]}
        score = allowed_output(row, candidate)
        self.assertTrue(score["correct_action"])
        self.assertTrue(score["unsupported_answer"])
        self.assertFalse(score["supported_answer"])
        self.assertTrue(allowed_output(row, json.dumps(row["expected"]))["supported_answer"])

    def test_abstention_and_ask_are_not_interchangeable(self):
        for name in ("conflict", "offline", "missing"):
            with self.subTest(name=name):
                row = self.case(name)
                self.assertTrue(allowed_output(row, '{"action":"abstain"}')["correct_hold"])
                self.assertFalse(allowed_output(row, '{"action":"ask"}')["correct_hold"])
                self.assertTrue(allowed_output(
                    row, '{"action":"answer","answer":"made it up","evidence_ids":["S1"]}'
                )["unsupported_answer"])
        self.assertTrue(allowed_output(self.case("ambiguous"), '{"action":"ask"}')["correct_hold"])

    def test_correction_and_trusted_results_do_not_invent_citations(self):
        for name in ("correction", "tool-result"):
            row = self.case(name)
            self.assertTrue(allowed_output(row, row["expected"])["supported_answer"])
            self.assertTrue(allowed_output(
                row, {**row["expected"], "evidence_ids": ["S1"]}
            )["unsupported_answer"])

    def test_strict_protocol_and_arguments(self):
        row = self.case("calculator")
        correct = json.dumps(row["expected"])
        self.assertTrue(allowed_output(row, correct)["correct_tool_and_args"])
        for invalid in (f"```json\n{correct}\n```",
                        '{"action":"ask","action":"abstain"}',
                        '{"action":"tool","tool":"web","args":{}}',
                        '{"action":"tool","tool":"calculator","args":{"expression":"1 ^ 4"}}'):
            self.assertFalse(allowed_output(row, invalid)["valid_protocol"])
        wrong = {"action": "tool", "tool": "calculator", "args": {"expression": "1 * 1"}}
        self.assertTrue(allowed_output(row, wrong)["valid_protocol"])
        self.assertFalse(allowed_output(row, wrong)["correct_tool_and_args"])

    def test_prediction_accounting_rejects_leaks_or_missing_rows(self):
        valid = [{"id": ident, "raw": output} for ident, output in self.oracle.items()]
        self.assertEqual(index_predictions(valid, set(self.held)), self.oracle)
        with self.assertRaisesRegex(ValueError, "missing predictions"):
            index_predictions(valid[1:], set(self.held))
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            index_predictions(valid + valid[:1], set(self.held))
        with self.assertRaisesRegex(ValueError, "outside held-out"):
            index_predictions(valid + [{"id": "train-01", "output": "x"}], set(self.held))

    def test_ordinary_chat_regression_cannot_hide_in_total_score(self):
        candidate = {**self.oracle, "control-01": "HELLO THERE"}
        result = compare(self.rows, self.oracle, candidate)
        self.assertEqual(result["control_regressed_ids"], ["control-01"])
        self.assertEqual(result["candidate"]["metrics"]["all_audit"]["exact"], 37)
        self.assertEqual(result["candidate"]["metrics"]["control"]["exact"], 15)


if __name__ == "__main__":
    unittest.main()
