"""Tests for the pilot's narrow output check; the fixture owner scores independently too."""
import unittest

from train_grounded_adapter import result


class StructuredPilotScoring(unittest.TestCase):
    def test_grounded_answer_must_match_value_and_source(self):
        expected={"action":"answer","answer":"Dock C","evidence_ids":["S2"]}
        self.assertTrue(result(expected,'{"action":"answer","answer":"Dock C","evidence_ids":["S2"]}')["exact"])
        self.assertFalse(result(expected,'{"action":"answer","answer":"Dock B","evidence_ids":["S2"]}')["body_correct"])
        self.assertTrue(result(expected,'{"action":"answer","answer":"Dock C","evidence_ids":["S9"]}')["unexpected_citation"])

    def test_json_only_and_no_duplicate_keys(self):
        expected={"action":"abstain"}
        self.assertFalse(result(expected,'{"action":"abstain","action":"answer"}')["parsed_contract"])
        self.assertFalse(result(expected,'{"action":"abstain"} I am not sure.')["exact"])
        self.assertTrue(result(expected,'{"action":"abstain"}')["exact"])

    def test_calculator_candidate_uses_exact_arguments(self):
        expected={"action":"tool","tool":"calculator","args":{"expression":"7 * 9"}}
        self.assertFalse(result(expected,'{"action":"tool","tool":"calculator","args":{"expression":"8 * 9"}}')["exact"])
        self.assertTrue(result(expected,'{"tool":"calculator","args":{"expression":"7 * 9"},"action":"tool"}')["exact"])

    def test_literal_control_does_not_require_json(self):
        self.assertTrue(result("Paris","Paris")["exact"])
        self.assertFalse(result("Paris",'{"action":"answer","answer":"Paris","evidence_ids":[]}')["exact"])


if __name__=="__main__":
    unittest.main()
