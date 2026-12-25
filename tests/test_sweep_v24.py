import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src import sweep_v24 as s


class SweepTests(unittest.TestCase):
    def test_grid_and_validation_only(self):
        g = s.grid()
        self.assertEqual(len(g), 26)
        self.assertEqual(len({s.digest(c) for c in g}), 26)
        self.assertEqual({c["steps"] for c in g if c["mode"] != "cnn"}, {2, 4, 6, 8})
        for i, c in enumerate(g):
            cmd = s.command(Path("new"), i, c, Path("data"))
            self.assertEqual(cmd[cmd.index("--phase")+1], "validation")
            self.assertIn("--require-cuda", cmd)
            self.assertIn("--resume", cmd)

    def test_plan_is_immutable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = s.ensure_plan(root)
            self.assertEqual(expected, s.ensure_plan(root))
            altered = copy.deepcopy(expected)
            altered["seeds"] = [1, 2, 3]
            (root/"plan.json").write_text(json.dumps(altered))
            with self.assertRaises(ValueError):
                s.ensure_plan(root)

    def test_aggregate_rejects_incomplete_and_mixed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = s.ensure_plan(root)
            (root/"shards").mkdir()
            for i, cfg in enumerate(expected["configurations"]):
                macs = 290080 if cfg["mode"] == "cnn" else 56448
                rows = [dict(config=cfg, seed=seed, parameters=9146, samples=10000,
                             epoch_log=[{}]*20, accuracy_pct=90 if i==0 else 89.5,
                             nominal_macs=macs, effective_acs=0,
                             arithmetic_proxy_uj=s.Costs().energy_uj(macs),
                             forward_ms_per_image=.1) for seed in s.SEEDS]
                data = dict(schema=s.SCHEMA, source="trained_runs", protocol=dict(
                    phase="validation", seeds=s.SEEDS, **s.SETTINGS),
                    code_sha256=expected["code_sha256"], split_sha256="same",
                    versions={}, device="cuda", gpu="T4", n_train=50000, n_validation=10000,
                    runs=rows)
                path = root/"shards"/f"{i:03d}.json"
                path.write_text(json.dumps(data))
            combined, selected = s.aggregate(root, expected)
            self.assertEqual(len(combined["runs"]), 78)
            self.assertEqual(selected["indices"], [0, 2])
            last = json.loads(path.read_text())
            last["gpu"] = "other"
            path.write_text(json.dumps(last))
            with self.assertRaises(ValueError):
                s.aggregate(root, expected)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                s.aggregate(root, expected)


try:
    import torch
    from src.quant_v24 import Logits, quantize, evaluate
    from src.research_v2 import CompactCNN
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torchvision", "snntorch"}:
        raise
    torch = None


@unittest.skipIf(torch is None, "ML dependencies not installed")
class QuantizationTests(unittest.TestCase):
    def test_real_int8_kernels_on_synthetic_inputs(self):
        torch.set_num_threads(1)
        x = torch.rand(8, 1, 28, 28)
        y = torch.arange(8)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=4)
        model = Logits(CompactCNN()).eval()
        int8, types = quantize(model, loader)
        self.assertEqual(tuple(int8(x).shape), (8,10))
        self.assertTrue(any("quantized" in t and "Conv" in t for t in types))
        self.assertEqual(evaluate(int8, loader)["samples"], 8)
