"""Paired seed comparison against the matched CNN; one predeclared contrast."""
import argparse
import json
import math
import statistics
from pathlib import Path
from scipy.stats import t

def paired_summary(baseline, candidate, margin_pp, confidence=.95):
    if set(baseline) != set(candidate) or len(baseline) < 2:
        raise ValueError("At least two identical seed IDs are required")
    if not 0 < confidence < 1 or not math.isfinite(margin_pp) or margin_pp <= 0:
        raise ValueError("Confidence and noninferiority margin must be valid")
    diffs = [candidate[s] - baseline[s] for s in sorted(baseline)]
    if not all(math.isfinite(v) for v in diffs):
        raise ValueError("Non-finite differences")
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    q = float(t.ppf((1 + confidence)/2, n-1))
    lower, upper = mean-q*se, mean+q*se
    # Two-sided 95% CI corresponds to a conservative one-sided alpha=.025 bound.
    return {"n": n, "mean_difference_pp": mean, "sample_sd_pp": sd,
            "confidence": confidence, "ci_pp": [lower,upper],
            "margin_pp": margin_pp, "lower_bound_above_negative_margin": bool(lower > -margin_pp),
            "lower_bound_above_zero": bool(lower > 0)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("--candidate-index", type=int, required=True)
    p.add_argument("--margin-pp", type=float, required=True,
                   help="Scientifically justified margin, declared before test examination")
    p.add_argument("--out", required=True)
    args=p.parse_args()
    data=json.loads(Path(args.results).read_text())
    if data.get("source") != "trained_runs":
        raise ValueError("Expected trained v2 results")
    if not 0 <= args.candidate_index < len(data["summaries"]):
        p.error("Candidate index out of range")
    candidate=data["summaries"][args.candidate_index]["config"]
    if candidate["mode"] == "cnn":
        p.error("Candidate must be an SNN")
    def by_seed(rows):
        d={r["seed"]:r["accuracy_pct"] for r in rows}
        if len(d)!=len(rows):
            raise ValueError("Duplicate seed/config rows")
        return d
    base=by_seed([r for r in data["runs"] if r["config"]["mode"]=="cnn"])
    cand=by_seed([r for r in data["runs"] if r["config"]==candidate])
    summary=paired_summary(base,cand,args.margin_pp)
    result={"phase":data["protocol"]["phase"], "candidate":candidate, **summary,
            "caveats":"Exploratory unless comparison, margin, confidence and analysis were locked before final test. Assumes approximately normal independent seed differences; no multiplicity correction or test-example sampling uncertainty."}
    dest=Path(args.out)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
