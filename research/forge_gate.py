"""Fail-closed candidate promotion checks. No automatic deployment."""
import math
import unittest

def evaluate(baseline, candidate, audit_baseline, audit_candidate):
    def valid(a,b):
        return bool(a) and set(a)==set(b) and all(type(v) is bool for v in list(a.values())+list(b.values()))
    if not valid(baseline,candidate) or not valid(audit_baseline,audit_candidate):
        raise ValueError("Incomplete or invalid test results")
    if set(baseline)&set(audit_baseline):
        raise ValueError("Selection and audit must be disjoint")
    regressions=[k for a,b in [(baseline,candidate),(audit_baseline,audit_candidate)] for k in a if a[k] and not b[k]]
    improved=sum(candidate.values())>sum(baseline.values())
    return {"eligible":improved and not regressions and all(audit_candidate.values()),"regressions":regressions,"selection_score":sum(candidate.values())/len(candidate),"audit_score":sum(audit_candidate.values())/len(audit_candidate)}

class Tests(unittest.TestCase):
    def test_improvement(self):
        self.assertTrue(evaluate({"a":False},{"a":True},{"b":True},{"b":True})["eligible"])
    def test_regression(self):
        self.assertFalse(evaluate({"a":True,"c":False,"d":False},{"a":False,"c":True,"d":True},{"b":True},{"b":True})["eligible"])
    def test_audit_failure(self):
        self.assertFalse(evaluate({"a":False},{"a":True},{"b":False},{"b":False})["eligible"])
    def test_overlap(self):
        with self.assertRaises(ValueError): evaluate({"a":False},{"a":True},{"a":False},{"a":True})
    def test_missing(self):
        with self.assertRaises(ValueError): evaluate({"a":False},{},{"b":True},{"b":True})
if __name__=="__main__":
    unittest.main()
