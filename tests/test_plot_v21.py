import json
from pathlib import Path
import unittest
from src.plot_v2 import points

class PlotTests(unittest.TestCase):
    def test_historical(self):
        rows,title=points(json.loads(Path("results/seed_benchmark.json").read_text()))
        self.assertEqual(len(rows),3)
        self.assertIn("population SD",title)
        rows,title=points(json.loads(Path("results/exploratory_v1_corrected.json").read_text()))
        self.assertEqual(len(rows),9)
        self.assertIn("single run",title)
        self.assertTrue(any("λ=0.05" in r[0] for r in rows))
    def test_v2(self):
        rows,title=points({"source":"trained_runs","protocol":{"dataset":"fashion","phase":"validation"},
                           "summaries":[{"config":{"mode":"cnn","lambda":0,"steps":1,"lr":.002},
                                         "accuracy_pct":{"mean":80,"sample_std":None},
                                         "arithmetic_proxy_uj":{"mean":1,"sample_std":None}}]})
        self.assertIn("lr=0.002",rows[0][0])
        self.assertIn("validation",title)
