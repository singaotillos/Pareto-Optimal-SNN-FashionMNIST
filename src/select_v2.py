"""Prespecified validation-only selection for the v2.2 primary contrast."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .protocol_v21 import SCHEMA, atomic_json, check_config, lock_from_validation

RULE = "max CNN accuracy; minimum SNN arithmetic proxy strictly below CNN and within accuracy margin; ties higher accuracy then index"

def select(data, margin_pp):
    if not math.isfinite(margin_pp) or not 0 < margin_pp < 100:
        raise ValueError("Provide a positive, scientifically justified accuracy margin (percentage points)")
    if (data.get("schema") != SCHEMA or data.get("source") != "trained_runs"
            or data.get("protocol", {}).get("phase") != "validation"):
        raise ValueError("Only completed v2.1 validation results can be selected")
    rows = data["summaries"]
    seeds = data["protocol"]["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two distinct validation seeds required")
    for row in rows:
        check_config(row["config"])
        matched = [r["seed"] for r in data["runs"] if r["config"] == row["config"]]
        if row["n"] != len(seeds) or sorted(matched) != sorted(seeds):
            raise ValueError("Incomplete or duplicated validation runs")
        if any(not math.isfinite(row[key]["mean"]) for key in ("accuracy_pct", "arithmetic_proxy_uj")):
            raise ValueError("Invalid summary")
    def accuracy(i):
        return rows[i]["accuracy_pct"]["mean"]
    def energy(i):
        return rows[i]["arithmetic_proxy_uj"]["mean"]
    cnn = [i for i, row in enumerate(rows) if row["config"]["mode"] == "cnn"]
    if not cnn:
        raise ValueError("Missing CNN baseline")
    ref = min(cnn, key=lambda i: (-accuracy(i), energy(i), i))
    eligible = [i for i, row in enumerate(rows) if row["config"]["mode"] != "cnn"
                and accuracy(i) >= accuracy(ref) - margin_pp and energy(i) < energy(ref)]
    if not eligible:
        return {"status": "no_eligible_candidate", "cnn_index": ref, "indices": [],
                "margin_pp": margin_pp, "rule": RULE}
    candidate = min(eligible, key=lambda i: (energy(i), -accuracy(i), i))
    return {"status": "selected", "cnn_index": ref, "indices": [ref, candidate],
            "margin_pp": margin_pp, "rule": RULE}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation")
    p.add_argument("--margin-pp", type=float, required=True)
    p.add_argument("--out", required=True, help="Selection report, including no-candidate status")
    p.add_argument("--lock", required=True, help="Lock created only when a candidate qualifies")
    args = p.parse_args()
    if Path(args.out).exists() or Path(args.lock).exists():
        p.error("Selection and lock are immutable; choose unused paths")
    raw = Path(args.validation).read_bytes()
    data = json.loads(raw)
    outcome = select(data, args.margin_pp)
    outcome["validation_sha256"] = hashlib.sha256(raw).hexdigest()
    if outcome["status"] == "selected":
        lock = lock_from_validation(data, outcome["indices"], outcome["validation_sha256"])
        atomic_json(args.lock, lock)
    atomic_json(args.out, outcome)
    print(json.dumps(outcome, indent=2))

if __name__ == "__main__":
    main()
