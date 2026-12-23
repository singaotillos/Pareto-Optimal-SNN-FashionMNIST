import unittest
from src.stats_v2 import paired_summary

class StatsTests(unittest.TestCase):
    def test_original_six_epochs(self):
        ann=dict(enumerate([87.47,87.62,87.09,87.11,87.43]))
        snn=dict(enumerate([87.12,87.72,88.24,87.59,87.88]))
        r=paired_summary(ann,snn,1.0)
        self.assertAlmostEqual(r["mean_difference_pp"],.366)
        self.assertAlmostEqual(r["ci_pp"][0],-.319203,places=5)
        self.assertAlmostEqual(r["ci_pp"][1],1.051203,places=5)
        self.assertFalse(r["lower_bound_above_zero"])
    def test_mismatched_seeds(self):
        with self.assertRaises(ValueError):
            paired_summary({1:90,2:91},{1:90,3:91},1)
