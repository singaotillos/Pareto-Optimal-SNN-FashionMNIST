import copy
import unittest

from src.select_v2 import select

def fixture():
    rows = [{"config": {"mode": mode, "steps": 1 if mode=="cnn" else 4,
                        "lambda": 0 if mode=="cnn" else .08, "lr": lr},
             "accuracy_pct": {"mean": acc}, "arithmetic_proxy_uj": {"mean": energy}, "n": 2}
             for mode, lr, acc, energy in [
               ("cnn", .001, 90, 1.2), ("cnn", .005, 89, 1.2),
               ("snn_uniform", .001, 89.5, .5), ("snn_energy", .001, 89.1, .4),
               ("snn_energy", .005, 87, .1)]]
    return {"schema":"research-v2.1","source":"trained_runs",
            "protocol":{"phase":"validation","seeds":[42,123]},
            "summaries":rows,
            "runs":[{"config":row["config"],"seed":seed} for row in rows for seed in [42,123]]}

class SelectionTests(unittest.TestCase):
    def test_candidate(self):
        self.assertEqual(select(fixture(),1)["indices"],[0,3])
    def test_no_candidate(self):
        self.assertEqual(select(fixture(),.1)["status"],"no_eligible_candidate")
    def test_reject_test_and_incomplete(self):
        data = fixture()
        data["protocol"]["phase"]="test"
        with self.assertRaises(ValueError):
            select(data,1)
        data=fixture()
        data["runs"].pop()
        with self.assertRaises(ValueError):
            select(data,1)

if __name__ == "__main__":
    unittest.main()
