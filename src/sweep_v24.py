"""Resumable v2.4 exploratory validation only; never loads the official test set."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from .energy import Costs, pareto_indices
from .protocol_v21 import SCHEMA, atomic_json, digest
from .select_v2 import select

SEEDS = [101, 211, 307]
SETTINGS = dict(dataset="fashion", split_seed=3407, epochs=20, batch_size=128,
                widths=[8, 16], mac_pj=4.6, ac_pj=0.9)
LRS = [.0005, .005]
STEPS = [2, 4, 6, 8]
LAMBDAS = [.04, .08]
MARGIN = 1.0


def grid():
    return ([dict(mode="cnn", steps=1, lr=lr, **{"lambda": 0.})
             for lr in LRS] +
            [dict(mode=mode, steps=t, lr=lr, **{"lambda": lam})
             for t in STEPS for mode, lam in [("snn_none", 0.)] +
             [("snn_uniform", x) for x in LAMBDAS] for lr in LRS])


def training_hash():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for name in ("research_v2.py", "energy.py", "protocol_v21.py", "checkpoints_v21.py"):
        h.update(name.encode())
        h.update((root/name).read_bytes())
    return h.hexdigest()


def plan():
    return dict(schema="v2.4-exploratory-1", phase="validation",
                interpretation="Exploratory development; official Fashion-MNIST test previously observed.",
                settings=SETTINGS, seeds=SEEDS, configurations=grid(),
                screening_margin_pp=MARGIN, code_sha256=training_hash(),
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def ensure_plan(root):
    root.mkdir(parents=True, exist_ok=True)
    p = root/"plan.json"
    expected = plan()
    if p.exists():
        if json.loads(p.read_text()) != expected:
            raise ValueError("Plan or source changed; use a new v2.4 directory")
    else:
        if any(root.iterdir()):
            raise ValueError("Cannot initialize a plan over existing artifacts")
        atomic_json(p, expected)
    return expected


def command(root, index, cfg, data_root, require_cuda=True):
    s = SETTINGS
    cmd = [sys.executable, "-m", "src.research_v2", "--phase", "validation",
           "--dataset", s["dataset"], "--split-seed", str(s["split_seed"]),
           "--epochs", str(s["epochs"]), "--batch-size", str(s["batch_size"]),
           "--widths", *map(str, s["widths"]), "--mac-pj", str(s["mac_pj"]),
           "--ac-pj", str(s["ac_pj"]), "--models", cfg["mode"], "--steps", str(cfg["steps"]),
           "--lambdas", str(cfg["lambda"]), "--lr", str(cfg["lr"]), "--seeds", *map(str, SEEDS),
           "--data-root", str(data_root), "--checkpoint-dir", str(root/"checkpoints"),
           "--out", str(root/"shards"/f"{index:03d}.json"), "--resume"]
    return cmd + (["--require-cuda"] if require_cuda else [])


def verify_shard(data, cfg, expected):
    p = data.get("protocol", {})
    if (data.get("schema") != SCHEMA or data.get("source") != "trained_runs"
            or p.get("phase") != "validation" or p.get("seeds") != expected["seeds"]
            or any(p.get(k) != v for k, v in expected["settings"].items())
            or data.get("code_sha256") != expected["code_sha256"]):
        raise ValueError("Shard protocol mismatch")
    rows = data["runs"]
    if (len(rows) != len(expected["seeds"]) or
            sorted(r["seed"] for r in rows) != sorted(expected["seeds"]) or
            any(r["config"] != cfg or r["parameters"] != 9146 or
                r["samples"] != 10000 or len(r["epoch_log"]) != SETTINGS["epochs"] for r in rows)):
        raise ValueError("Incomplete or unmatched shard")
    costs = Costs(SETTINGS["mac_pj"], SETTINGS["ac_pj"])
    for row in rows:
        if (not 0 <= row["accuracy_pct"] <= 100 or not math.isfinite(row["forward_ms_per_image"])
                or row["forward_ms_per_image"] < 0 or not math.isfinite(row["arithmetic_proxy_uj"])):
            raise ValueError("Invalid metrics")
        if abs(row["arithmetic_proxy_uj"] - costs.energy_uj(row["nominal_macs"], row["effective_acs"])) > 1e-9:
            raise ValueError("Invalid operation proxy")
    return rows


def aggregate(root, expected):
    runs, summaries = [], []
    identity = None
    hashes = {}
    for index, cfg in enumerate(expected["configurations"]):
        path = root/"shards"/f"{index:03d}.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        rows = verify_shard(data, cfg, expected)
        current = {k: data[k] for k in ("split_sha256", "code_sha256", "versions", "device", "gpu", "n_train", "n_validation")}
        if identity is not None and current != identity:
            raise ValueError("Shard dataset, environment or split differs")
        identity = current
        runs.extend(rows)
        summary = dict(config=cfg, n=len(rows))
        for k in ("accuracy_pct", "arithmetic_proxy_uj", "forward_ms_per_image"):
            values = [r[k] for r in rows]
            summary[k] = dict(mean=statistics.mean(values), sample_std=statistics.stdev(values))
        summaries.append(summary)
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
    data = dict(schema=SCHEMA, source="trained_runs",
                protocol=dict(phase="validation", seeds=expected["seeds"], **expected["settings"]),
                runs=runs, summaries=summaries, **identity,
                plan_sha256=digest(expected), shard_sha256=hashes,
                pareto_indices=pareto_indices((r["accuracy_pct"]["mean"], r["arithmetic_proxy_uj"]["mean"]) for r in summaries))
    return data, select(data, expected["screening_margin_pp"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run", "aggregate"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--max-shards", type=int, default=1, help="Maximum new complete configurations per GPU session")
    args = p.parse_args()
    if args.max_shards < 1:
        p.error("Positive shard budget required")
    expected = ensure_plan(args.root)
    if args.action == "plan":
        print(json.dumps(expected, indent=2))
    elif args.action == "run":
        completed = new = 0
        for i, cfg in enumerate(expected["configurations"]):
            out = args.root/"shards"/f"{i:03d}.json"
            if out.exists():
                verify_shard(json.loads(out.read_text()), cfg, expected)
                completed += 1
                continue
            if new >= args.max_shards:
                continue
            subprocess.run(command(args.root, i, cfg, args.data_root), check=True)
            verify_shard(json.loads(out.read_text()), cfg, expected)
            completed += 1
            new += 1
        print(f"Verified shards: {completed}/{len(grid())}", flush=True)
    else:
        data, selection = aggregate(args.root, expected)
        for name, payload in (("validation.json", data), ("selection.json", selection)):
            path = args.root/name
            if path.exists():
                if json.loads(path.read_text()) != payload:
                    raise ValueError(f"Existing {name} differs; no overwrite")
            else:
                atomic_json(path, payload)
        print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
