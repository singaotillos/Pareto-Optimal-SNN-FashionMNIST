# Research v2.3 — archived matched-architecture benchmark

**Status:** Fashion-MNIST v2.2 validation and locked test completed; v2.3 archives and audits the results. This is a research draft, not a release or a physical-energy benchmark.

## Experimental provenance

- Training revision: `ffb4daae5b0693e0a899d22a30a6c09359c3da54`; Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, snnTorch 1.0.0, NumPy 2.1.3.
- [Original Kaggle GPU output, version 387663190](https://www.kaggle.com/code/singaotillos/snn-fashion-mnist-v2-2-final-locked-test/output?scriptVersionId=387663190) — training and all ten final checkpoints saved before a JSON serialization error in the statistical postprocessing.
- [Kaggle CPU recovery, version 387861748](https://www.kaggle.com/code/singaotillos/snn-fashion-mnist-v2-2-cpu-postprocessing/output?scriptVersionId=387861748) — postprocessing revision `378977dce53e494e34bc8f8fcfb579d7e82df393`; no model retraining or inference. Two attempted CPU mounts failed; dataset creation failed because of duplicate filenames. The successful CPU run used the complete original result JSON and analysis plan downloaded from Kaggle. Direct comparison of the downloaded GPU and CPU archives confirms identical SHA-256 for both files.
- Original Kaggle notebooks are private; the numerical artifacts and code in this branch allow independent CPU verification. The ten checkpoints remain in the private GPU output; [checkpoint manifest](../results/v2.2/checkpoint_manifest.json) records their actual byte hashes from the downloaded GPU archive. Weights and Fashion-MNIST binaries are not committed.
- Historical v1 JSON and images are preserved. New exact fan-out AC accounting and caching assumptions differ from v1; numerical proxies should not be compared across conventions without qualification.

## Validation-only model selection

Fashion-MNIST: 50,000 training, 10,000 stratified validation, 10,000 official held-out test examples. Equal model capacity (9,146 trainable parameters), widths 8/16, Adam, batch size 128, 20 epochs. Four model families (CNN, unregularized SNN, uniform-rate SNN, energy-weighted SNN) × five learning rates × three validation seeds (42, 123, 2026) = **60 validation runs**.

The [recorded plan](../results/v2.2/preregistration.json) fixes a 1.0 percentage-point margin. The pilot was observed before the plan was finalized; the plan states no screening or test results were used to choose the threshold. This is a study-specific tolerance, not an independently established application requirement or publicly timestamped preregistration.

The selector maximizes CNN validation accuracy and then minimizes the SNN arithmetic proxy among candidates within 1 pp of that CNN and with strictly smaller proxy. The selection is exactly reproducible from the archived validation JSON and yields indices 4 and 11.

| Selected model | Validation accuracy mean ± sample SD (%) | Arithmetic proxy mean ± sample SD (µJ/image) | LR |
|---|---:|---:|---:|
| CNN | 90.4133 ± 0.1429 | 1.334368 ± 0 | 0.005 |
| Conv-SNN uniform, T=4, λ=0.08 | 89.4167 ± 0.3493 | 0.307991 ± 0.005864 | 0.0005 |

The validation accuracy difference (−0.9967 pp) was just within the selection margin. The final test is a separate experiment on five new seeds (11, 19, 23, 31, 47), with no post-test retuning.

## Locked test results

| Model | Accuracy mean ± sample SD (%) | Arithmetic proxy mean ± sample SD (µJ/image) | Forward time mean ± sample SD (ms/image, T4) |
|---|---:|---:|---:|
| CNN, 9,146 parameters | 89.930 ± 0.181 | 1.334368 ± 0 | 0.004118 ± 0.000697 |
| Conv-SNN uniform, 9,146 parameters | 88.596 ± 0.394 | 0.308118 ± 0.004905 | 0.038983 ± 0.001510 |

| Seed | CNN accuracy (%) | SNN accuracy (%) | SNN − CNN (pp) | SNN proxy (µJ/image) |
|---:|---:|---:|---:|---:|
| 11 | 89.86 | 88.49 | −1.37 | 0.315247 |
| 19 | 90.24 | 89.18 | −1.06 | 0.306748 |
| 23 | 89.92 | 88.47 | −1.45 | 0.310843 |
| 31 | 89.77 | 88.11 | −1.66 | 0.304092 |
| 47 | 89.86 | 88.73 | −1.13 | 0.303658 |

Primary paired Student 95% CI (n=5): mean −1.334 pp, sample SD 0.244 pp, CI [−1.637, −1.031] pp. The lower bound does not exceed −1 pp; **noninferiority is not demonstrated**. In fact the full interval lies below −1 pp under the stated assumptions. The margin must not be changed after observing the test. The test is conditional on approximately normal independent seed differences and does not quantify test-example sampling uncertainty.

The SNN proxy is **76.91% lower** (ratio CNN/SNN ≈4.33). The CNN uses 290,080 nominal MACs; the SNN uses 56,448 nominal MACs (cached static input) and mean 53,841.18 effective ACs. The illustrative coefficients are 4.6 pJ/MAC and 0.9 pJ/AC; memory, routing, batch normalization, pooling, neuron state, and other system costs are excluded. Forward timing includes activity accounting, and the SNN was about 9.47× slower on the reported T4 timing. Neither timing nor the proxy establishes electrical energy savings.

![Locked test: mean ± sample SD, non-dominated points among two configurations](../results/v2.2/final_test.svg)

Both plotted mean points are non-dominated among these two configurations: the CNN is more accurate; the SNN has lower modeled arithmetic cost. This is not dominance over the CNN, a global Pareto optimum, or proof of hardware energy reduction. Energy-weighted regularization was screened, but the selected SNN uses uniform regularization; no final superiority claim about the energy-weighted method is supported.

## Archive and reproducibility

All ten text/figure artifacts below are original Kaggle outputs, retained unchanged:

- [Validation JSON](../results/v2.2/lr_validation.json), [selection](../results/v2.2/selection.json), [lock](../results/v2.2/locked_config.json), [preregistration](../results/v2.2/preregistration.json), [analysis plan](../results/v2.2/analysis_plan.json), [training revision](../results/v2.2/revision.txt).
- [Final test JSON](../results/v2.2/final_test.json), [paired statistics](../results/v2.2/paired_stats.json), [SVG](../results/v2.2/final_test.svg), [CPU recovery provenance](../results/v2.2/postprocess_provenance.json).
- Additional [checkpoint manifest](../results/v2.2/checkpoint_manifest.json), calculated from the GPU output archive rather than supplied by the training run.

Reproduce without GPU, from the repository root (SciPy and Matplotlib required):

```bash
python -m unittest discover -s tests -p test_archived_v22.py -v
python -m src.select_v2 results/v2.2/lr_validation.json --margin-pp 1.0 --out /tmp/snn_selection.json --lock /tmp/snn_lock.json
python -m src.stats_v2 results/v2.2/final_test.json --candidate-index 1 --margin-pp 1.0 --out /tmp/snn_paired.json
python -m src.plot_v2 results/v2.2/final_test.json --out /tmp/snn_final.svg
```

Use unused output paths for selection/lock. The audit test checks integrity, lock consistency, disjoint seeds, per-run arithmetic, summary statistics and the exact selection; the recomputed Student interval is compared within numerical tolerance because SciPy builds can differ in the final floating-point digits. SVG timestamps and rendering can differ by environment. Do not overwrite the archived originals.

## Before release / Zenodo

- [x] Complete locked training and CPU postprocessing.
- [x] Archive raw validation/test runs, selection, locked plan, figure and provenance.
- [x] Verify the result and selection independently on CPU.
- [ ] Review the draft and final CI; no merge into main in this phase.
- [ ] Decide whether to publish checkpoint weights separately under an appropriate license, verify full environment and archive accessibility.
- [ ] Review prior-work context and limitations; no claim of method novelty solely from uniform spike regularization.
- [ ] Hardware measurements and broader dataset experiments remain future work.
- [ ] Author approves release metadata and public Zenodo deposit; do not invent a DOI or mark a draft as published.
