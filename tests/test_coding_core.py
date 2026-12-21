import json
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from coding_core_fixture import FIXTURE, compact, payload
from coding_core_score import evaluate, result, rows_from, verify


class CodingCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=rows_from(FIXTURE)
        cls.audit={r["id"]:r for r in cls.rows if r["split"]=="audit"}

    def case(self,kind,key):
        return self.audit[f"corecode-audit-{kind}-{key}"]

    def test_all_teacher_targets_are_behavior_checked_and_reproducible(self):
        self.assertEqual(FIXTURE.read_bytes(),payload())
        self.assertEqual(zlib.crc32(payload()),0xd6c23f09)
        self.assertEqual(verify(self.rows),{"train":101,"audit":32,"control":16})

    def test_code_equivalent_implementation_not_exact_teacher_still_works(self):
        row=self.case("js","compose-0")
        code="function packetAmount0(a, b) { return b * 3 + a; }"
        proof=evaluate(row,compact({"code":code,"action":"patch"}))
        self.assertTrue(proof["behavior"])
        self.assertFalse(proof["exact"])
        exact=evaluate(row,compact({"code":row["expected"]["code"],"action":"patch"}))
        self.assertTrue(exact["exact"])
        self.assertTrue(exact["behavior"])
        missing=evaluate(row,code)
        self.assertTrue(missing["recoverable_body"])
        self.assertFalse(missing["behavior"])

    def test_wrong_arithmetic_boundary_and_test_are_not_hidden_by_json(self):
        row=self.case("python","ceiling-0")
        self.assertFalse(evaluate(row,{"action":"patch","code":"def capped_score0(x):\n    return max(11, x)"})["behavior"])
        test=self.case("test","0")
        self.assertTrue(evaluate(test,{"action":"test","args":[19],"want":True})["behavior"])
        self.assertFalse(evaluate(test,{"action":"test","args":[18],"want":True})["behavior"])
        self.assertFalse(evaluate(test,{"action":"test","args":[19],"want":1})["behavior"])

    def test_unrestricted_candidate_python_or_js_is_not_executed(self):
        py=self.case("python","ceiling-0")
        js=self.case("js","ceiling-0")
        for code in ("def capped_score0(x):\n    return min(11,x) if x < 20 else print(x)",
                     "def capped_score0(x):\n    y = 11\n    return min(y,x)"):
            self.assertFalse(evaluate(py,{"action":"patch","code":code})["behavior"])
        for code in ("function cappedScore0(x) { return Math.min(11,x); } alert(1)",
                     "function cappedScore0(x) { return\nMath.min(11,x); }",
                     "function cappedScore0(x) { return min(11,x); }"):
            self.assertFalse(evaluate(js,{"action":"patch","code":code})["behavior"])

    def test_html_accessible_target_and_contents_are_mandatory(self):
        button=self.case("html","fragment-4")
        for code in ('<button id="reset-token">Reset</button>',
                     '<button id="reset-token" type="button"></button>Reset',
                     '<button id="reset-token" type="button" onclick="noop()">Reset</button>'):
            self.assertFalse(evaluate(button,{"action":"patch","code":code})["behavior"])
        label=self.case("html","fragment-0")
        self.assertFalse(evaluate(label,{"action":"patch","code":'<label for="different">Ink amount</label>'})["behavior"])

    def test_css_quick_check_preserves_layout_mode_and_actual_gap(self):
        row=self.case("css","wrap-0")
        for code in ("display:flex;gap:9px", "display:flex;flex-wrap:wrap;gap:17px",
                     "display:flex;flex-wrap:wrap;gap:9px;color:red;"):
            self.assertFalse(evaluate(row,{"action":"patch","code":code})["behavior"])
        self.assertTrue(evaluate(row,{"action":"patch","code":"gap:9px; flex-wrap:wrap;display:flex;"})["behavior"])

    def test_clarify_and_ordinary_are_independent(self):
        row=self.case("ask","1")
        self.assertFalse(evaluate(row,{"action":"patch","code":"display:flex;"})["behavior"])
        self.assertFalse(evaluate(row,{"action":"ask","need":"maximum"})["behavior"])
        self.assertTrue(evaluate(row,{"action":"ask","need":"breakpoint"})["behavior"])
        held=[r for r in self.rows if r["split"]!="train"]
        oracle=[dict(id=r["id"],output=r["expected"] if isinstance(r["expected"],str)
                     else json.dumps(r["expected"])) for r in held]
        score=result(self.rows,oracle)
        self.assertEqual(score["metrics"]["audit"]["behavior"],32)
        self.assertEqual(score["metrics"]["control"]["behavior"],16)
        with self.assertRaisesRegex(ValueError,"missing held-out"):
            result(self.rows,oracle[:-1])


if __name__=="__main__":
    unittest.main()
