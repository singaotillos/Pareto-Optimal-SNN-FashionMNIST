"""Plot actual completed v2 JSON or archived v1 five-seed/exploratory points."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "none"
from .energy import pareto_indices

def points(data):
    if data.get("source") == "trained_runs":
        rows=[]
        for row in data["summaries"]:
            c=row["config"]
            e,a=row["arithmetic_proxy_uj"],row["accuracy_pct"]
            label=f'{c["mode"]} T={c["steps"]} λ={c["lambda"]}'
            if "lr" in c: label+=f' lr={c["lr"]:g}'
            rows.append((label,e["mean"],a["mean"],e["sample_std"],a["sample_std"]))
        protocol=data["protocol"]
        return rows,f'{protocol["dataset"]} — {protocol["phase"]} (mean ± sample SD)'
    if data.get("source")=="historical_exploratory_transcription":
        return [(r["model"],r["energy_uj"],r["accuracy_pct"],None,None)
                for r in data["points"]],"Historical exploratory comparison (single run; corrected proxy)"
    if "ann" in data and "balanced_conv_snn" in data:
        a,s=data["ann"],data["balanced_conv_snn"]
        rows=[(f"ANN {key.replace('_',' ')}",a["energy_uj_analytical"],r["mean"],0,r["std"])
              for key,r in a["accuracy_pct_by_epoch_budget"].items()]
        c=data["config"]
        rows.append((f'Balanced Conv-SNN T=4 λ={c["lambda_reg"]}',s["energy_uj_estimated"]["mean"],
                     s["accuracy_pct"]["mean"],s["energy_uj_estimated"]["std"],s["accuracy_pct"]["std"]))
        return rows,"Historical seed benchmark (mean ± population SD; nominal proxy)"
    raise ValueError("Unsupported results schema")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("--out",required=True)
    p.add_argument("--log-energy",action="store_true")
    args=p.parse_args()
    out=Path(args.out)
    if out.name=="pareto_frontier_snn_en.png":
        p.error("Original tracked figure is reserved; choose a new filename")
    rows,title=points(json.loads(Path(args.results).read_text()))
    front=pareto_indices((a,e) for _,e,a,_,_ in rows)
    fig,ax=plt.subplots(figsize=(11,7))
    for i,(label,e,a,es,accs) in enumerate(rows):
        color="#16803c" if i in front else "#64748b"
        ax.errorbar(e,a,xerr=es,yerr=accs,fmt="o",color=color,capsize=3)
        ax.annotate(label,(e,a),xytext=(6,8 if i%2==0 else -13),
                    textcoords="offset points",fontsize=8)
    if args.log_energy:
        ax.set_xscale("log")
    ax.set(xlabel="Arithmetic energy proxy (µJ/image)",ylabel="Top-1 accuracy (%)",title=title)
    ax.grid(alpha=.2)
    ax.margins(x=.15,y=.18)
    fig.text(.12,.015,"Green: non-dominated among plotted configurations. Not physical energy or a global optimum.",fontsize=9)
    fig.tight_layout(rect=[0,.035,1,1])
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
