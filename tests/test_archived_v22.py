"""Audit the archived Fashion-MNIST v2.2 result, without model training."""
import hashlib
import json
from pathlib import Path
import statistics
import unittest

from src.select_v2 import select
from src.protocol_v21 import lock_from_validation, check_lock
from src.stats_v2 import paired_summary
from src.energy import Costs, pareto_indices

ROOT = Path(__file__).resolve().parents[1] / "results" / "v2.2"

def read(name):
    return json.loads((ROOT / name).read_text())

def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()

class ArchivedV22Tests(unittest.TestCase):
    def test_provenance_and_lock(self):
        p = read("postprocess_provenance.json")
        plan = read("analysis_plan.json")
        v = read("lr_validation.json")
        d = read("final_test.json")
        lock = read("locked_config.json")
        prereg = read("preregistration.json")
        self.assertEqual(sha("final_test.json"), p["source_sha256"])
        self.assertEqual(sha("analysis_plan.json"), p["analysis_plan_sha256"])
        for name, digest in p["generated_sha256"].items():
            self.assertEqual(sha(name), digest)
        self.assertEqual(sha("lr_validation.json"), lock["validation_sha256"])
        self.assertEqual(plan["revision"], p["training_revision"])
        self.assertEqual(prereg["revision"], plan["revision"])
        self.assertEqual(prereg["margin_pp"], plan["margin_pp"])
        self.assertEqual(prereg["seeds"], plan["seeds"])
        self.assertEqual((ROOT / "revision.txt").read_text().strip(), plan["revision"])
        self.assertEqual(d["locked_config"], lock)
        self.assertEqual(d["protocol"]["phase"], "test")
        self.assertEqual(v["protocol"]["phase"], "validation")
        self.assertEqual(len(v["runs"]), 60)
        self.assertEqual(len(v["summaries"]), 20)
        self.assertEqual(len(d["runs"]), 10)
        self.assertEqual(len(d["summaries"]), 2)
        self.assertEqual(d["protocol"]["seeds"], plan["seeds"])
        self.assertFalse(set(v["protocol"]["seeds"]) & set(plan["seeds"]))
        self.assertFalse(p["retrained"])
        self.assertEqual(p["device"], "CPU")
        self.assertEqual(len(read("checkpoint_manifest.json")["checkpoint_sha256"]), 10)

    def test_selection_reproducible(self):
        v = read("lr_validation.json")
        plan = read("analysis_plan.json")
        result = select(v, plan["margin_pp"])
        result["validation_sha256"] = sha("lr_validation.json")
        self.assertEqual(result, read("selection.json"))
        self.assertEqual(result["indices"], [4, 11])
        lock = lock_from_validation(v, result["indices"], result["validation_sha256"])
        self.assertEqual(lock, read("locked_config.json"))
        d = read("final_test.json")
        settings = {k: d["protocol"][k] for k in lock["settings"]}
        self.assertEqual(check_lock(lock, settings, d["split_sha256"],
                                    d["code_sha256"], d["protocol"]["seeds"]),
                         [s["config"] for s in d["summaries"]])

    def test_paired_result_and_energy_proxy(self):
        d = read("final_test.json")
        plan = read("analysis_plan.json")
        stats = read("paired_stats.json")
        costs = Costs(d["protocol"]["mac_pj"], d["protocol"]["ac_pj"])
        rows_by_model = []
        for s in d["summaries"]:
            rows = [r for r in d["runs"] if r["config"] == s["config"]]
            self.assertEqual(sorted(r["seed"] for r in rows), sorted(plan["seeds"]))
            self.assertEqual(s["n"], len(rows))
            for r in rows:
                self.assertEqual(r["parameters"], 9146)
                self.assertEqual(r["samples"], 10000)
                self.assertEqual(len(r["epoch_log"]), plan["epochs"])
                self.assertAlmostEqual(costs.energy_uj(r["nominal_macs"], r["effective_acs"]),
                                       r["arithmetic_proxy_uj"], places=12)
            for metric in ["accuracy_pct", "arithmetic_proxy_uj", "forward_ms_per_image"]:
                values = [r[metric] for r in rows]
                self.assertAlmostEqual(statistics.mean(values), s[metric]["mean"], places=12)
                self.assertAlmostEqual(statistics.stdev(values), s[metric]["sample_std"], places=12)
            rows_by_model.append({r["seed"]: r["accuracy_pct"] for r in rows})
        pair = paired_summary(*rows_by_model, plan["margin_pp"])
        for key in ["n", "confidence", "margin_pp", "lower_bound_above_negative_margin",
                    "lower_bound_above_zero"]:
            self.assertEqual(pair[key], stats[key])
        for key in ["mean_difference_pp", "sample_sd_pp"]:
            self.assertAlmostEqual(pair[key], stats[key], places=10)
        for actual, expected in zip(pair["ci_pp"], stats["ci_pp"]):
            self.assertAlmostEqual(actual, expected, places=10)
        self.assertFalse(pair["lower_bound_above_negative_margin"])
        self.assertEqual(pareto_indices((s["accuracy_pct"]["mean"],
                                        s["arithmetic_proxy_uj"]["mean"])
                                       for s in d["summaries"]), d["pareto_indices"])

if __name__ == "__main__":
    unittest.main()
