# Reducing AI Energy Consumption: ANN vs. SNN on Fashion-MNIST

> **Research v2.0 — development branch.** No new trained v2 results are claimed.
> See [controlled validation protocol](docs/research-v2.md) and [scientific corrections](docs/scientific-corrections.md).
> The historical results below use population SD and an arithmetic-only energy proxy;
> the architecture-matched CNN comparison and physical validation are still pending.
> The original plot is retained as historical, not a validated Pareto frontier.

An independent mini research project (Master's / engineering level) exploring **frugal AI** (Green AI) through **Spiking Neural Networks (SNNs)**. The goal is to compare a classic dense network (ANN) with neuromorphic SNNs, then optimize the **accuracy / energy** trade-off on Fashion-MNIST.

## Research Question

> Can a spiking neural network (SNN), which transmits information through sparse spike events, match or exceed a classic ANN's accuracy while significantly reducing inference energy?

## Key Results

### Fixed-seed multi-run benchmark (5 seeds, Tesla T4)

| Model | Accuracy (mean ± std) | Estimated energy (SOP) | Conv1 / Conv2 activity | vs. ANN energy |
|---|---:|---:|---:|---:|
| ANN (2 epochs, original budget) | 85.59% ± 0.39% | 0.935 µJ/image (analytical) | 100% / 100% | Baseline |
| ANN (6 epochs, iso-epoch budget) | 87.34% ± 0.21% | 0.935 µJ/image (analytical) | 100% / 100% | Baseline |
| **Balanced Conv-SNN (T=4, λ=0.08, 6 epochs)** | **87.71% ± 0.37%** | **0.300 ± 0.004 µJ/image** | **4.48% ± 0.52% / 14.83% ± 0.51%** | **-67.9%** |

> Fixed-seed multi-run protocol (`--seeds 42 123 2026 7 999`), GPU: Tesla T4. ANN energy is analytical (fixed by architecture, 4.6 pJ/MAC). SNN energy is estimated from measured spike rates (0.9 pJ/SOP). Raw per-seed values: `results/seed_benchmark.json`.

### Full 9-experiment exploratory study (single run)

| Model | Accuracy | Neural activity | Estimated energy (SOP) | vs. ANN energy |
|---|---:|---:|---:|---:|
| Classic ANN (baseline) | 85.99% | 100% | 0.935 µJ/image | Baseline |
| Standard SNN (T=10) | 80.44% | 26.60% | 9.239 µJ/image (corrected proxy) | +888.1% |
| Optimized SNN (T=4) | 80.34% | 32.45% | 3.696 µJ/image (corrected proxy) | +295.3% |
| Event-Driven SNN (T=4, rate coding) | 81.03% | 28.54% (in) / 30.97% (hid) | 0.209 µJ/image | -77.6% |
| Conv-Event-SNN (T=4, rate coding) | 80.44% | 28.54% (in) / 9.17% (conv) | 0.126 µJ/image | -86.5% |
| Direct-Coding Conv-SNN (T=4) | 81.30% | 36.61% / 24.96% | 1.724 µJ/image | +84.4% |
| Membrane-Readout Conv-SNN (T=4, λ=0.05) | 89.79% | 37.39% / 20.20% | 1.082 µJ/image | +15.7% |
| Pareto Conv-SNN (T=4, λ=0.5) | 77.38% | 0.36% / 5.09% | 0.264 µJ/image | -71.8% |
| **Balanced Conv-SNN (T=4, λ=0.08)** | **87.40%** | **4.45% / 14.54%** | **0.300 µJ/image** | **-67.9%** |

> GPU energy measured with [CodeCarbon](https://mlco2.github.io/codecarbon/) on a Tesla T4 (Google Colab). The SOP estimate uses order-of-magnitude assumptions (4.6 pJ/MAC for ANN dense ops, 0.9 pJ/SOP for event-driven SNN ops; neuromorphic-hardware-inspired reference, e.g. Intel Loihi).

**Headline finding:** across 5 fixed seeds, the Balanced Conv-SNN reaches **87.71% ± 0.37%** at **0.300 ± 0.004 µJ/image**, versus **85.59% ± 0.39%** (ANN, 2 epochs) and **87.34% ± 0.21%** (ANN, 6 epochs) at **0.935 µJ/image**. This describes an observed accuracy/arithmetic-proxy trade-off versus the original ANN baseline, with slightly higher observed mean accuracy (superiority/equivalence not established) than the iso-epoch ANN at ~68% lower estimated inference energy.

![Accuracy?energy Pareto frontier (ANN vs. SNN)](pareto_frontier_snn_en.png)


## What the Experiments Show

1. **Real sparsity, GPU mismatch (Exp. 1).** The SNN activates only ~26.6% mean hidden firing rate, but on a dense GPU it consumes *more* energy (82.72 J vs. 69.43 J). Sparsity only pays off on hardware that can skip zero events.
2. **Temporal saturation point (Exp. 2).** Sweeping `T ∈ {2, 4, 6, 10}` shows accuracy plateaus at **T=4** (80.34%); larger T adds latency/energy without accuracy gain.
3. **Input-layer bottleneck (Exp. 3).** The SOP model shows layer 1 dominates cost because the dense image is presented at every time step.
4. **Event-driven input encoding (Exp. 4).** Rate coding makes the input sparse (28.54% activity), yielding **0.209 µJ/image** (-77.6% vs. ANN) with 81.03% accuracy.
5. **Convolutional SNN (Exp. 5).** A conv SNN with rate-coded input reaches 80.44% at only **0.126 µJ/image** (-86.5%), showing architecture matters for energy.
6. **Direct coding + deeper conv (Exp. 6).** Direct/static input encoding with a 2-block conv SNN improves accuracy to 81.30% but raises estimated energy (1.724 µJ) because the first conv is computed densely.
7. **Membrane-potential readout (Exp. 7).** Reading out the final membrane potential (continuous) instead of summed spikes, plus light activity regularization (λ=0.05), reaches **89.79%** — above the ANN — at 1.082 µJ.
8. **Over-regularization (Exp. 8).** A strong spike penalty (λ=0.5) collapses activity (0.36%/5.09%) and energy (0.264 µJ) but hurts accuracy (77.38%), revealing the sparsity/accuracy tension.
9. **Balanced Pareto point (Exp. 9).** A moderate penalty (λ=0.08) finds a sweet spot: **87.40% accuracy, 0.300 µJ/image** (-67.9% vs. ANN). This point dominates the original MLP baseline on the two reported point estimates, not necessarily a matched CNN or physical energy.

## Repository

- Code: https://github.com/singaotillos/Pareto-Optimal-SNN-FashionMNIST
- DOI: *(to be added after the Zenodo v1.0.0 release)*

## How to Cite

If you use this work, please cite it (see `CITATION.cff`):

> Lmaimouni, A. (2026). *Sparse Spiking Convolutional Networks for Frugal AI: An Accuracy-Energy Pareto Study on Fashion-MNIST* (v1.0.0). Independent Researcher, Tangier, Morocco. https://github.com/singaotillos/Pareto-Optimal-SNN-FashionMNIST


## Reproduce

### Option A — Google Colab (recommended)
1. Open `notebook/Exp01_ANN_vs_SNN_Energy.ipynb` in Colab.
2. Enable a GPU: `Runtime > Change runtime type > T4 GPU`.
3. Run cells in order (Experiments 1–9).
4. The final cell generates a fresh plot as `pareto_frontier_snn_rerun.png`. The tracked image is historical.

### Option B — Local
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
Then open the notebook with Jupyter/VS Code.

### Multi-seed reproducibility benchmark
```bash
python src/benchmark_seeds.py --seeds 42 123 2026 7 999 --epochs-ann 2 6 --epochs-snn 6 --lambda-reg 0.08
```
This now writes `results/seed_benchmark_rerun.json` (sample SD and batch-size-weighted rates; original JSON preserved) with mean ± std over fixed seeds (ANN accuracy at 2 and 6 epochs, Balanced Conv-SNN accuracy/energy/firing rates).

## Repository Structure

```text
.
├── notebook/
│   └── Exp01_ANN_vs_SNN_Energy.ipynb     # Experiments 1-9 (Colab-ready; exports pareto_frontier_snn_en.png)
├── report/
│   └── preprint.md                       # Short scientific report (preprint)
├── src/
│   └── benchmark_seeds.py                # Fixed-seed multi-run benchmark (mean ± std)
├── results/                              # Generated benchmark outputs (JSON)
├── legacy/                               # Original French exports (not for publication)
├── CITATION.cff                          # Citation metadata (GitHub/Zenodo)
├── LICENSE                               # MIT license
├── requirements.txt
└── README.md
```

## Limitations (Honest)

- **Statistical scope:** the flagship ANN vs. Balanced Conv-SNN comparison uses 5 fixed seeds (mean±std/min/max in `results/seed_benchmark.json`); the 9-experiment ablation table is single-run/exploratory.
- **GPU determinism:** fixed seeds and deterministic flags are used, but bit-exact results can still vary across GPU hardware/drivers.
- **GPU energy (CodeCarbon):** machine-level measurement (includes data loading/overhead), not isolated neural compute; hence the complementary SOP estimate.
- **SOP estimate is analytical:** pJ/op values are literature order-of-magnitude assumptions, not measurements on real neuromorphic hardware.
- **Short training:** 2 ± 6 epochs depending on experiment; sufficient for comparative trends, not SOTA.
- **Benchmark scope:** Fashion-MNIST only; generalization to harder datasets (CIFAR-10, DVS Gesture, N-MNIST) is future work.
- **Fairness caveat:** the ANN baseline is a simple MLP; a stronger ANN/CNN baseline should be included for a strict architecture-matched comparison.

## Next Research Directions

- Expand fixed-seed confirmation and report sample SD and confidence intervals.
- Compare against a small CNN baseline with matched parameter count.
- Test temporal encodings (latency/TTFS, population coding) vs. rate coding.
- Sweep regularization strength λ systematically to map the full Pareto front.
- Evaluate on event-based data (DVS Gesture / N-MNIST) and on neuromorphic hardware/simulators (Intel Lava/Loihi).

## References

- Eshraghian et al., *Training Spiking Neural Networks Using Lessons From Deep Learning*, Proceedings of the IEEE, 2023. arXiv:2109.12894.
- Davies et al., *Loihi: A Neuromorphic Manycore Processor with On-Chip Learning*, IEEE Micro, 2018.
- Yao et al., *Spike-driven Transformer*, NeurIPS 2023.
- CodeCarbon — https://mlco2.github.io/codecarbon/
- snnTorch — https://snntorch.readthedocs.io/
- Xiao et al., *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747, 2017.

## Author

**Ayoub Lmaimouni** — Independent Researcher, Tangier, Morocco.  
Independent project carried out as an exploration in frugal AI / neuromorphic computing.
