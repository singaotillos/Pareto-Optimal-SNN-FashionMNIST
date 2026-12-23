# v2.0 research protocol (work in progress)

**No v2 accuracy or energy results have been measured yet.** The original JSON
and reported historical results remain unchanged. Do not compare the new exact
valid-fanout AC counting with historical nominal-rate estimates without labeling
the accounting basis.

## Hypotheses and controls

1. A matched Conv-SNN can achieve a prespecified noninferiority margin relative
   to a CNN with the same trainable parameter count (9,146 on Fashion-MNIST).
2. Energy-weighted activity regularization can yield a better empirical trade-off
   than uniform firing-rate regularization under comparable training budgets.
3. The arithmetic proxy does not establish wall-plug energy savings.

Use the same widths, seeds, batch order, epoch budget and learning rate. Tune
each family on validation with comparable search budgets; then lock settings.
Fashion-MNIST official training set is stratified into 50k/10k; the official
10k test is not loaded in validation mode. CIFAR-10 is supported as a secondary
dataset; the event-based benchmarks N-MNIST and DVS Gesture remain future work.
Use new confirmation seeds and predeclare the accuracy tolerance (e.g. 1
percentage point, subject to scientific justification) before inspecting test
results. A formal noninferiority conclusion needs a confidence interval and a
prespecified margin; five seeds alone may be insufficient.

## Run

Use Python 3.11 and pinned CPU dependencies (GPU wheels can be selected using
the matching PyTorch installer for the target CUDA version).

```bash
python -m pip install -r requirements-v2.txt
python -m src.research_v2 --epochs 20 --steps 4 --lambdas 0.08 --out results/v2_validation.json
python -m src.research_v2 --models snn_uniform snn_energy --steps 1 2 4 6 8 10 --lambdas 0 0.01 0.03 0.05 0.08 0.1 0.2 0.5 --out results/v2_sweep.json
python -m src.plot_v2 results/v2_sweep.json --out results/v2_pareto.png
```

The full sweep is expensive: use a smaller screening grid before confirmation.
Review the validation results, then manually create a locked JSON list selecting
configs, e.g. (illustration only; not measured winners):

```json
[
  {"mode":"cnn","steps":1,"lambda":0},
  {"mode":"snn_energy","steps":4,"lambda":0.08}
]
```

```bash
python -m src.research_v2 --phase test --locked-config locked.json --seeds 11 19 23 31 47 --out results/v2_test.json
```

Keep the split seed, widths, learning rate, dataset, epoch budget and other
settings identical to the validation protocol. Commit the locked settings and
the raw JSON before reporting. Never optimize using test scores.

## Energy conventions and limits

The code uses nominal dense MAC counts and counts actual valid connections
activated by binary spikes in the second convolution and classifier. The first
convolution is evaluated once. The illustrative costs are 4.6 pJ/MAC and
0.9 pJ/AC, not measurements from a T4 or Loihi. Vary both coefficients in a
sensitivity analysis. Batch normalization, pooling, LIF updates, memory traffic,
routing and quantization are not priced. Forward timing is instrumented but
includes activity accounting and does not measure electrical energy.
A dense sparse-aware ANN comparator and quantized deployment are follow-up work.

Uniform loss adds lambda times mean rates; energy loss adds lambda times
effective AC cost normalized by matched dense CNN MAC cost. This is a baseline
implementation, not a claim of novel energy regularization. Compare against
prior SynOps-loss methods (Sorbaro et al., 2020, DOI 10.3389/fnins.2020.00662).
Use NeuroBench (DOI 10.1038/s41467-025-56739-4) and Horowitz (DOI
10.1109/ISSCC.2014.6757323) for methodological context.

## Physical benchmark plan (not yet run)

- Fixed device/driver, batch sizes, warm-up and repeated timed forward passes.
- Synchronize accelerators; document measurement duration and sampling rate.
- Record idle and active power, gross and incremental joules/image, throughput,
  latency and uncertainty. Use dedicated power counters or external meters.
- Evaluate CPU/GPU and a neuromorphic target where available. Do not extrapolate
  measured dense GPU performance to neuromorphic hardware.
- Publish logs, checkpoints, environment, split, raw and aggregate results.

## Prespecified statistical contrast

After locking a single SNN candidate and a scientifically justified margin,
run the paired-seed analysis. For example, if the candidate occupies index 1:

```bash
python -m src.stats_v2 results/v2_test.json --candidate-index 1 --margin-pp 1.0 --out results/v2_paired.json
```

The 1-point margin is illustrative, not a scientifically approved threshold.
The report gives a two-sided 95% Student interval for the paired accuracy
difference, flags the lower bound relative to zero and minus the margin, and
documents assumptions. It does not account for test-sample uncertainty or
multiple comparisons. Do not claim statistical equivalence from a failure to
reject superiority.
