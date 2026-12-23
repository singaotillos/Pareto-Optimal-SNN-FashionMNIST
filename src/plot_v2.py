"""Plot validation/test Pareto points directly from an actual v2 JSON run."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    data = json.loads(Path(args.results).read_text())
    if data.get("source") != "trained_runs":
        raise ValueError("Expected v2 training results")
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, row in enumerate(data["summaries"]):
        c = row["config"]
        energy, accuracy = row["arithmetic_proxy_uj"], row["accuracy_pct"]
        x, y = energy["mean"], accuracy["mean"]
        ax.errorbar(x, y, xerr=energy["sample_std"], yerr=accuracy["sample_std"],
                    fmt="o", color="green" if i in data["pareto_indices"] else "gray")
        ax.annotate(f'{c["mode"]} T={c["steps"]} λ={c["lambda"]}', (x,y),
                    xytext=(4,4), textcoords="offset points", fontsize=7)
    ax.set(xlabel="Arithmetic energy proxy (µJ/image)", ylabel="Top-1 accuracy (%)",
           title=f'{data["protocol"]["dataset"]} — {data["protocol"]["phase"]} (mean ± SD)')
    ax.grid(alpha=.2)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)

if __name__ == "__main__":
    main()
