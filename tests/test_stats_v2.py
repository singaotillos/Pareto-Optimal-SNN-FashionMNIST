"""Regression tests for native JSON serialization of paired seed statistics."""
import json
import unittest
from src.stats_v2 import paired_summary

class PairedSummaryTests(unittest.TestCase):
    def test_nonzero_variance_serializes(self):
        baseline = {11: 90., 19: 91., 23: 89., 31: 90., 47: 91.}
        candidate = {11: 89.8, 19: 91., 23: 89.2, 31: 89.9, 47: 90.9}
        result = paired_summary(baseline, candidate, 1.)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["n"], 5)
        self.assertAlmostEqual(result["mean_difference_pp"], -.04)
        self.assertIs(type(result["lower_bound_above_negative_margin"]), bool)
        self.assertIs(type(result["lower_bound_above_zero"]), bool)
        self.assertTrue(result["lower_bound_above_negative_margin"])
        self.assertFalse(result["lower_bound_above_zero"])

    def test_zero_variance_serializes(self):
        result = paired_summary({11: 90., 19: 91.}, {11: 89., 19: 90.}, 1.)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["ci_pp"], [-1., -1.])
        self.assertFalse(result["lower_bound_above_negative_margin"])

if __name__ == "__main__":
    unittest.main()
