# Research v2.4 — exploratory temporal / regularization sweep

**Status: implementation and proposed protocol; no new trained results.**
The archived v2.2 locked result remains primary and unchanged. In particular, the 1 pp noninferiority criterion was not met. This next study was designed after observing it and cannot reset the official Fashion-MNIST test to an unseen holdout. No test set is used by the v2.4 driver or quantization script. A future independent confirmation (e.g. separately planned dataset or genuinely untouched external evaluation) must be designed before further testing.

## Fixed development grid

| Factor | Values |
|---|---|
| Architecture | 8/16 filters; 9,146 trainable parameters |
| CNN reference | 2 learning rates, 0.0005 and 0.005 |
| SNN steps | 2, 4, 6, 8 |
| SNN activity regularization | none (λ=0), uniform (λ=0.04 or 0.08) |
| SNN learning rates | same two rates as CNN |
| Seeds | 101, 211, 307 (new training seeds, not independent data) |
| Split | stratified 50,000/10,000 from Fashion-MNIST training set only; split seed 3407 |
| Budget | 20 epochs, batch size 128; 26 configs × 3 seeds = 78 runs |

The new split reuses images from the previously used training/validation pool; it is a development split, not an independent confirmation. The finite grid prioritizes temporal depth and the uniform regularizer selected in v2.2; an energy-weighted regularizer is omitted here to bound compute. Equal LR grids per architecture and equal epoch budgets do not equalize compute across T. No optimization on v2.2 test metrics, no widening of the margin, and no global Pareto claims. The 1 pp screening margin is carried forward as a heuristic, not a statistical noninferiority claim. Choose the CNN with highest validation mean, then the lowest proxy SNN within 1 pp and strictly below CNN proxy, with the original deterministic tie rule. If none qualifies, report it.

## Run in bounded GPU sessions

From a clean checkout of the approved v2.4 commit, install pinned requirements. Use a **new private persistent** directory (not v2.2 checkpoints, not GitHub). Verify the GPU, dependencies, and disk space before launch. Example:

```bash
python -m src.sweep_v24 plan --root /path/to/private/v24
python -m src.sweep_v24 run --root /path/to/private/v24 --data-root /path/to/data --max-shards 1
python -m src.sweep_v24 aggregate --root /path/to/private/v24
python -m src.plot_v2 /path/to/private/v24/validation.json --out /path/to/private/v24/validation.svg
```

Repeat the run command until all 26 shards are complete. Each shard contains three seed runs; checkpointing occurs every epoch via the existing runner. CUDA is mandatory for training, and a changed GPU/software identity is not silently treated as the same run. Keep the same environment for every shard. Do not change the plan or code mid-sweep. The CPU aggregation refuses partial grids, mismatched identities, or mismatched cost accounting, reconstructs all summaries from raw runs, and records shard hashes. It never creates a test lock. Inspect available disk space; Kaggle output persistence is session/version-dependent. For Kaggle, retain a private saved dataset or prior notebook output of the entire experiment directory at every completed session, including plan, checkpoints and shards. Copy to writable storage before resuming; do not rely on /kaggle/working surviving an interrupted session. Verify the saved copy before shutting down. Never overwrite the prior backup.

## Quantized ANN (secondary comparison)

After aggregation, on an x86 CPU environment with the pinned PyTorch build:

```bash
python -m src.quant_v24 --root /path/to/private/v24 --data-root /path/to/data
```

This uses **only the new selected CNN** checkpoints, all three development seeds, 1,024 randomly chosen training images for static post-training INT8 calibration, and the same development validation data for evaluation. Actual quantized convolution and linear modules are required. It reports FP32 and INT8 accuracy, nominal MACs and single-thread CPU instrumented forward latency. No training/fine-tuning, official test or physical energy measurement. Quantization backend and checkpoint/split/calibration fingerprints are recorded. CPU timings are not directly comparable to T4 timings; do not apply the FP32 4.6 pJ/MAC coefficient to INT8 and claim energy savings. Memory, routing, neuron overhead and hardware-specific energy remain unmeasured.

## Analysis and next gate

Report full validation grid, mean/sample SD, empirical accuracy–proxy Pareto front, and latency separately with hardware context. Report failures and any missing runs; do not silently exclude seeds. Compare quantized CNN accuracy and same-CPU timing separately. Before claims of improved generalization, decide and record a genuinely independent evaluation and a justified statistical plan. Do not merge or issue a new release until review. No result from this proposed study is yet a measured result.
