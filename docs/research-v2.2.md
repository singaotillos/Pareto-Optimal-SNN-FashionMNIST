# v2.2 — preregistration and GPU execution checklist

Status: **executed on Fashion-MNIST; archived in v2.3.** See [results and reproducibility audit](research-v2.3.md). The following checklist records the pre-execution procedure; the approved study-specific 1.0 pp margin and locked test results are now in `results/v2.2/`. No physical energy measurements are provided.

## Before the validation screen

- Pin the Git revision, Python/PyTorch/snnTorch versions and GPU model.
- Use the 50k/10k stratified training/validation split, seeds 42/123/2026,
  20 epochs, batch size 128, Adam. Four model families, 5 LR values
  (0.0001, 0.0005, 0.001, 0.002, 0.005); T=4 and lambda=0.08 for
  regularized SNNs. CNN and unregularized SNN have lambda=0.
- Justify and fix the primary accuracy margin, in percentage points, before
  inspecting validation. **1.0 pp is a proposal, not a validated choice.**
- Primary selection rule: best mean validation accuracy CNN (tie: lower
  arithmetic proxy, then index); among SNNs with mean accuracy at least
  CNN minus the margin and strictly lower arithmetic proxy, select minimum
  proxy (tie: higher accuracy, then index). If no candidate qualifies,
  report this and stop; no test or post-hoc threshold changes.
- Fixed final seeds: 11, 19, 23, 31, 47. Primary paired accuracy contrast
  and two-sided 95% Student interval; lower bound must exceed minus
  the prespecified margin for noninferiority. Seed-level uncertainty
  is not test-sample uncertainty. Five seeds may be inadequate.

## Execution

Open the [GPU notebook](../notebook/Research_v2_1_Colab.ipynb), run
the dependency checks and optional pilot, and record the margin and rule
before enabling the full screen. Use persistent checkpoints. Do not
compare synthetic test metrics with Fashion-MNIST.

After validation, select using the fixed rule (example only, if 1.0 pp is approved):

```bash
python -m src.select_v2 results/v2_lr_validation.json --margin-pp 1.0 --out results/v2_selection.json --lock results/v2_lock.json
```

Archive the raw validation results, selection report, locked config and
primary analysis plan before running the held-out test. The selector
does not create a lock if no eligible candidate exists. Do not run a
test until the plan has been approved and archived.

The arithmetic proxy is conditional on illustrative coefficient choices,
not hardware power measurements. Report physical energy separately.
Experiments have finished; review the results and limitations before merging or formal publication.
