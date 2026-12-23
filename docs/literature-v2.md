# Related work: Fashion-MNIST and arithmetic proxies

Targeted review, not an exhaustive survey or a leaderboard. Values are as reported, not re-run. NR = not reported in the cited comparison; NA = not applicable. Accuracy definitions, training budgets, splits, coding and hardware differ; no direct ranking or energy superiority is implied.

| Study / model | Dataset | Accuracy (%) | T / timing | Parameters | Encoding / readout | Evaluation protocol | Energy method | Hardware target | Source |
|---|---|---:|---|---:|---|---|---|---|---|
| IDE-LIF (2021) | Fashion-MNIST | 90.07 ± 0.10 | 5 | 478k | Implicit equilibrium training, LIF | 5 trials, Table 1 | NR for this row | NR for this row | [NeurIPS 2021, Table 1][ide] |
| IDE-IF (2021) | Fashion-MNIST | 90.04 ± 0.09 | 5 | 478k | Implicit equilibrium training, IF | 5 trials, Table 1 | NR for this row | NR for this row | [NeurIPS 2021, Table 1][ide] |
| TSSL-BP (as reproduced in IDE paper) | Fashion-MNIST | 89.75 ± 0.03 | 5 | 478k | Temporal spike learning | 5 trials, Table 1 | NR for this row | NR for this row | [Secondary comparator][ide] |
| STDP-CSNN (2024) | Fashion-MNIST | 88.72 ± 0.23 | First-spike timing; not fixed T | NR | Supervised STDP, gradient method | Reported aggregate, 10-fold / seeds | NR for this row | NR for this row | [NeurIPS 2024][stdp] |
| SoftHebb-CNN hybrid (2024) | Fashion-MNIST | 91.86 ± 0.14 | NA for CNN | NR | Hybrid comparator | Reported aggregate, 10-fold / seeds | NR for this row | NR for this row | [NeurIPS 2024][stdp] |
| Historical Balanced Conv-SNN (this repository) | Fashion-MNIST | 87.71 ± 0.37 | 4 | See historical architecture | Direct, membrane | 5 seeds, population SD | Nominal SOP proxy 0.300 ± 0.004 µJ/image | T4 simulation; proxy not physical | [Archived JSON](../results/seed_benchmark.json) |
| v2 matched CNN / SNN | Fashion-MNIST | Pending | 1 / 4 proposed | 9,146 each | ReLU / direct LIF + leaky readout | Validation and locked fresh-seed test | MAC/valid AC model, physical benchmark pending | GPU simulation | [Protocol](research-v2.md) |

Other methodological references:

- [TTFS sparse regularization, Scientific Reports (2024)][ttfs]: activity regularization and time-to-first-spike coding; no exact accuracy copied from plotted values.
- [Sorbaro et al. (2020)][sorbaro]: prior differentiable SynOps-based regularization. The proposed energy-weighted loss is not inherently novel.
- [NeuroBench (2025)][neurobench]: distinguish algorithm-level complexity and system-level measurements; report hardware/software context.
- [Horowitz (2014)][horowitz]: illustrative arithmetic cost assumptions, technology- and precision-dependent. No basis for direct GPU electrical-energy claims.

Potential contribution: controlled compact-model comparison, exact valid fan-out accounting, and paired-seed trade-off analysis. Originality remains to be demonstrated against prior work and ablations, not inferred from low parameter count or T alone.

[ide]: https://proceedings.neurips.cc/paper_files/paper/2021/file/79a49b3e3762632813f9e35f4ba53d6c-Paper.pdf
[stdp]: https://papers.nips.cc/paper_files/paper/2024/file/bfe593e151614c691323c08c0079c1f6-Paper-Conference.pdf
[ttfs]: https://doi.org/10.1038/s41598-023-50201-5
[sorbaro]: https://doi.org/10.3389/fnins.2020.00662
[neurobench]: https://doi.org/10.1038/s41467-025-56739-4
[horowitz]: https://doi.org/10.1109/ISSCC.2014.6757323
