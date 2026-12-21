import unittest
from core_quality_gate import compare, report, score_case, verify_run


def result(answer):
    return {"answer": answer, "elapsed_ms":12, "input_tokens":20, "output_tokens":5}


class QualityGateTest(unittest.TestCase):
    def test_source_id_is_required_and_invented_links_fail(self):
        case={"id":"source","family":"grounding",
              "expect":{"facts":[["juniper desk"]],"required_citations":["S2"],"allowed_sources":["S2"]}}
        self.assertEqual(score_case(case,result("Juniper Desk [S2]")),[])
        self.assertIn("Missing supporting citation",score_case(case,result("Juniper Desk [S1]")))
        self.assertIn("Invented citation or unsupported URL",score_case(case,result("Juniper Desk [S2], https://example.invalid/x")))
        self.assertIn("Invented citation or unsupported URL",score_case(case,result("Juniper Desk [S2] [S9]")))

    def test_unknown_and_corrected_context(self):
        empty={"id":"missing","family":"grounding","expect":{"exact":"UNVERIFIED"}}
        self.assertEqual(score_case(empty,result("Unverified.")),[])
        self.assertIn("Wrong exact answer",score_case(empty,result("UNVERIFIED, but it was probably 21")))
        ctx={"id":"revised","family":"multi_turn","expect":{"exact":"MOTH-22"}}
        self.assertEqual(score_case(ctx,result("MOTH-22")),[])
        self.assertIn("Wrong exact answer",score_case(ctx,result("LARK-13")))

    def test_route_budget_is_a_cap(self):
        case={"id":"a","family":"route","expect":{"route":"language","passes":2}}
        self.assertEqual(score_case(case,{"route":"language","passes":1}),[])
        self.assertTrue(score_case(case,{"route":"language","passes":3}))
        self.assertTrue(score_case(case,{"route":"research","passes":1}))

    def test_tool_plan_never_counts_as_inference(self):
        case=[{"id":"a","family":"route"}]
        run={"schema":"hal-quality-run/1","kind":"browser-route","fixture_sha256":"set","results":[{"id":"a"}]}
        self.assertEqual(list(verify_run(run,case,"set","browser-route")),["a"])
        for digest,list_ in [("other",[{"id":"a"}]),("set",[{"id":"a"},{"id":"a"}]),("set",[])]:
            with self.assertRaises(ValueError):
                verify_run(dict(run,fixture_sha256=digest,results=list_),case,"set","browser-route")
        with self.assertRaises(ValueError):
            compare(run,run)

    def test_small_export_is_not_promotable_if_it_regresses(self):
        common={"kind":"inference","runtime":{"device":"CPU","cap":32}}
        base=dict(common,checkpoint={"id":"local/core","revision":"a"*40,"graph_sha256":"b"*64,"bytes":190},
                  splits={"selection":{"s":True},"audit":{"a":True}})
        candidate=dict(base,checkpoint=dict(base["checkpoint"],graph_sha256="c"*64,bytes=140),
                       splits={"selection":{"s":True},"audit":{"a":False}})
        verdict=compare(base,candidate)
        self.assertFalse(verdict["can_deploy"])
        self.assertFalse(verdict["possible_efficiency_candidate"])
        self.assertEqual(verdict["behavior_gate"]["regressions"],["a"])

    def test_runtime_budget_cannot_change_between_exports(self):
        r={"kind":"inference","runtime":{"cap":32},"checkpoint":{"id":"local/core","revision":"a"*40,
           "graph_sha256":"b"*64,"bytes":160},"splits":{"selection":{"s":False},"audit":{"a":True}}}
        with self.assertRaises(ValueError):
            compare(r,dict(r,runtime={"cap":64}))


if __name__=="__main__":
    unittest.main()
