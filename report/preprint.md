# Sparse Spiking Convolutional Networks for Frugal AI: An Accuracy–Energy Pareto Study on Fashion-MNIST

**Author:** Ayoub Lmaimouni  
**Affiliation:** Independent Researcher, Tangier, Morocco  
**Original date:** 2026-04-11  
**Research revision:** 2026-12-25 (v2.3 draft)  
**Keywords:** frugal AI, Green AI, spiking neural networks, SNN, neuromorphic computing, sparsity, event-driven encoding, membrane potential readout, energy consumption, Fashion-MNIST

> **Revision note (v2.3 draft):** the locked architecture-matched experiment is complete. Historical accuracy figures are unchanged, and historical dense-input accounting corrections and original artifacts are preserved. No new physical energy measurements have been obtained.

---

## Abstract

Spiking Neural Networks (SNNs) promise lower arithmetic cost through sparse binary activity, but comparison to a weak baseline can overstate their benefit. We report a historical exploratory Fashion-MNIST study and a controlled follow-up with capacity-matched convolutional models (9,146 trainable parameters each). Four families and five learning rates were screened over three validation seeds, followed by a locked comparison of a CNN and a uniform-regularized Conv-SNN on five independent test seeds (20 epochs per model, Tesla T4). The SNN (T=4, λ=0.08) achieved 88.596% ± 0.394% top-1 accuracy compared with 89.930% ± 0.181% for the CNN (mean ± sample SD). The paired accuracy difference was −1.334 percentage points (two-sided 95% Student CI [−1.637, −1.031]), failing the predeclared 1-point noninferiority criterion. Its modeled arithmetic cost was 0.308118 versus 1.334368 µJ/image (76.91% reduction under illustrative coefficients). Both models are non-dominated among these two tested mean points; no global Pareto optimum or measured physical energy savings are established. The historical MLP comparison is retained explicitly as exploratory evidence. We release numerical artifacts, selection and analysis plans, and CPU verification code to support reproducibility.

## 1. Introduction

Training and inference of modern AI systems consume growing amounts of electricity and hardware resources. In contrast, biological brains perform complex perception at roughly 20 W. This motivates **frugal AI** (Green AI) and **neuromorphic computing**.

Spiking Neural Networks (SNNs) replace continuous activations with discrete spikes emitted when a membrane potential crosses a threshold (Leaky Integrate-and-Fire, LIF). In principle, a silent neuron triggers no synaptic operation, so sparse activity should reduce compute. In practice, conventional GPUs execute dense matrix multiplications regardless of zeros, creating an algorithm–hardware mismatch.

**Research question.** Can an SNN match or exceed a classic ANN's accuracy on Fashion-MNIST while reducing inference energy, and which design choices control the trade-off?

**Contributions.** (i) Historical exploratory ablations with corrected arithmetic accounting; (ii) a capacity-matched CNN/Conv-SNN comparison with equal-budget validation-only selection, disjoint confirmation seeds and a fixed paired contrast; (iii) a reproducible negative noninferiority result alongside a lower modeled arithmetic cost. The study evaluates established design choices rather than claiming a novel spike-regularization method.

## 2. Methodology

### 2.1 Dataset and task

- **Dataset:** Fashion-MNIST (60,000 train / 10,000 test, 28×28 grayscale, 10 classes).
- **Preprocessing:** `ToTensor()` + normalization `(mean=0.5, std=0.5)`.
- **Task:** image classification.

### 2.2 Models

| Model | Architecture | Readout / Encoding | T |
|---|---|---|---:|
| ANN baseline | MLP 784–256–10 (ReLU) | Dense | — |
| Standard SNN | MLP 784–256–10 (LIF, β=0.9) | Spike-count sum, dense input | 10 / 2–10 |
| Event-Driven SNN | MLP 784–256–10 (LIF) | Spike-count sum, rate-coded input | 4 |
| Conv-Event-SNN | Conv(1,16,k=3)+pool + FC(3136,10) | Spike-count sum, rate-coded input | 4 |
| Direct-Coding Conv-SNN | Conv(1,16)+BN+pool + Conv(16,32)+BN+pool + FC(1568,10) | Spike-count sum, direct/static input | 4 |
| Membrane-Readout Conv-SNN | Conv(1,12)+BN+pool + Conv(12,24)+BN+pool + FC(1176,10) | Final membrane potential (threshold=1000) | 4 |
| Pareto / Balanced Conv-SNN | Conv(1,8)+BN+pool + Conv(8,16)+BN+pool + FC(784,10) | Final membrane potential + spike-rate penalty | 4 |

All SNNs use `fast_sigmoid` surrogate gradients for backpropagation through spikes. The membrane-readout models use a non-spiking output LIF (very high threshold) so the final membrane potential provides a continuous gradient signal.

### 2.3 Training protocol

- Optimizer: Adam (`lr=1e-3` for MLP SNNs, `lr=2e-3` for conv SNNs).
- Loss: cross-entropy on accumulated output/membrane potential; Exp. 7–9 add `λ * (r1 + r2)` where `r1,r2` are mean spike rates (differentiable).
- Epochs: 2 (ANN/standard SNN), 4 (event-driven MLP), 5 (Conv-Event-SNN), 6 (conv SNN variants).
- Batch size: 128 train / 256 test.
- Hardware: Google Colab, Tesla T4 GPU.
- **Seed:** exploratory ablations are single-run; the main Balanced Conv-SNN vs. ANN comparison is a fixed-seed 5-run benchmark (seeds 42, 123, 2026, 7, 999) with deterministic flags.

### 2.4 Metrics

1. **Top-1 accuracy** on the test set (%).
2. **CodeCarbon component-level energy estimate** during inference (J) via CodeCarbon (`EmissionsTracker`).
3. **Activity rate (sparsity):** average fraction of neurons emitting a spike per time step.
4. **Estimated SOP energy** (µJ/image), analytical model:
   - ANN: `N_MAC × 4.6 pJ` (dense MAC reference).
   - SNN: `T × N_active_synapses × 0.9 pJ` for event-driven layers; continuous dense inputs counted as MACs on each evaluation (once if cached).
   - Reference values are order-of-magnitude (45 nm / neuromorphic literature; similar spirit to Intel Loihi SOP costs).

### 2.5 Controlled follow-up (v2.2)

The official 60k training images were stratified 50k/10k for training/validation; the 10k official test images were held out of screening. Both networks used two convolutional blocks (8/16 channels), a matched classifier and 9,146 trainable parameters. Adam, batch 128 and 20 epochs were fixed; each of four model families received the same five-LR grid (0.0001, 0.0005, 0.001, 0.002, 0.005), with validation seeds 42, 123, 2026. The selector maximized CNN validation accuracy, then minimized SNN proxy subject to accuracy within 1 pp of CNN and strictly lower proxy. Validation selected CNN LR=0.005 (90.4133%) and uniform-regularized Conv-SNN T=4, λ=0.08, LR=0.0005 (89.4167%). Their validation difference was −0.9967 pp. The recorded margin is a methodological choice; a pilot was observed before the plan was finalized, and the plan states that no screening/test data informed it. This was not a publicly timestamped preregistration. The locked test used seeds 11, 19, 23, 31, 47 and the predeclared paired Student 95% interval. See [methods and artifacts](../docs/research-v2.3.md).

## 3. Results

### 3.0 Primary matched-architecture locked test

| Model | Test accuracy (mean ± sample SD) | Arithmetic proxy (µJ/image) | Instrumented forward time (ms/image) |
|---|---:|---:|---:|
| CNN | 89.930% ± 0.181% | 1.334368 ± 0 | 0.004118 ± 0.000697 |
| Conv-SNN uniform, T=4, λ=0.08 | 88.596% ± 0.394% | 0.308118 ± 0.004905 | 0.038983 ± 0.001510 |

The paired mean difference (SNN minus CNN) was −1.334 pp (sample SD 0.244 pp, n=5), with two-sided 95% Student CI [−1.637, −1.031] pp. The lower bound does not exceed −1 pp; the entire interval is below −1 pp under the stated assumptions. **Noninferiority was not demonstrated** and the margin must not be changed retrospectively. The arithmetic proxy fell 76.91%; the instrumented T4 forward time was about 9.47× greater for the SNN. The CNN and SNN are non-dominated among the two reported mean points, not a global frontier. The arithmetic model prices nominal dense MACs and valid event ACs (4.6 and 0.9 pJ respectively, static first convolution cached for SNN) and excludes memory, routing, BN, pooling, LIF-state and other system costs. This is not measured energy. Uniform regularization won validation; no confirmed advantage of energy-weighted regularization is established.

![Architecture-matched test (mean ± sample SD)](../results/v2.2/final_test.svg)

Raw [validation](../results/v2.2/lr_validation.json), [test](../results/v2.2/final_test.json), [analysis plan](../results/v2.2/analysis_plan.json), [paired statistics](../results/v2.2/paired_stats.json) and [provenance](../results/v2.2/postprocess_provenance.json).

### 3.1 Historical fixed-seed multi-run benchmark (v1)

Protocol: 5 fixed seeds (`42, 123, 2026, 7, 999`), Tesla T4 GPU, Fashion-MNIST. The ANN was evaluated at both 2 epochs (original baseline budget) and 6 epochs (iso-epoch budget). The Balanced Conv-SNN used 6 epochs and λ=0.08. ANN SOP energy is analytical (architecture-fixed); SNN SOP energy is estimated from measured spike rates per run.

| Model | Accuracy (mean ± std) | Min / Max | Estimated energy (SOP) | vs. ANN energy |
|---|---:|---:|---:|---:|
| ANN (2 epochs) | 85.59% ± 0.39% | 85.10% / 86.23% | 0.935 µJ (analytical) | Baseline |
| ANN (6 epochs) | 87.34% ± 0.21% | 87.09% / 87.62% | 0.935 µJ (analytical) | Baseline |
| **Balanced Conv-SNN (T=4, λ=0.08, 6 epochs)** | **87.71% ± 0.37%** | **87.12% / 88.24%** | **0.300 ± 0.004 µJ** | **-67.9%** |

Balanced Conv-SNN activity (mean ± std): Conv1 **4.48% ± 0.52%**, Conv2 **14.83% ± 0.51%**.

**Interpretation.** The multi-seed result confirms the single-run finding: the balanced SNN is Pareto-dominant versus the original 2-epoch ANN baseline (higher accuracy, much lower estimated energy). Against the stronger 6-epoch ANN baseline, it retains ~68% lower estimated energy with comparable-to-slightly-higher mean accuracy (87.71% vs. 87.34%; a paired confirmatory confidence interval is required before claiming superiority or noninferiority). Raw per-seed values are provided in `results/seed_benchmark.json`.

### 3.2 Historical exploratory ablation (single run, Experiments 1–9)

| Model | Accuracy | CodeCarbon energy | Input / hidden activity | SOP energy | vs. ANN |
|---|---:|---:|---:|---:|---:|
| ANN | 85.99% | 69.43 J | 100% / 100% | 0.935 µJ | ? |
| SNN T=10 | 80.44% | 82.72 J | dense / 26.60% | 9.239 µJ | +888.1% |
| SNN T=4 | 80.34% | 83.11 J | dense / 32.45% | 3.696 µJ | +295.3% |
| SNN T=2 | 72.48% | 72.85 J | dense / 42.73% | 1.848 µJ | +97.7% (low acc.) |
| Event-Driven SNN T=4 | 81.03% | ? | 28.54% / 30.97% | 0.209 µJ | -77.6% |
| Conv-Event-SNN (rate coding) | 80.44% | ? | 28.54% in / 9.17% conv | 0.126 µJ | -86.5% |
| Direct-Coding Conv-SNN | 81.30% | ? | 36.61% / 24.96% | 1.724 µJ | +84.4% |
| Membrane-Readout Conv-SNN (λ=0.05) | 89.79% | ? | 37.39% / 20.20% | 1.082 µJ | +15.7% |
| Pareto Conv-SNN (λ=0.5) | 77.38% | ? | 0.36% / 5.09% | 0.264 µJ | -71.8% |
| **Balanced Conv-SNN (λ=0.08)** | **87.40%** | ? | **4.45% / 14.54%** | **0.300 µJ** | **-67.9%** |

**Observations.** (1) The standard SNN is sparse but uses more GPU energy than the ANN: dense hardware does not exploit zeros. (2) The single-run sweep suggests an accuracy plateau around T=4; controlled repetitions are required. (3) The dense first layer dominates SOP cost. (4) Rate-coded input makes both layers event-driven. (5) Convolution reduces energy but rate-coded conv alone does not close the accuracy gap. (6) Direct static encoding improves feature extraction but makes the first conv dense. (7) Membrane-potential readout reaches 89.79% (above ANN) but at higher energy. (8) Strong sparsity regularization collapses activity and accuracy. (9) Moderate regularization (λ=0.08) yields the Pareto-dominant balanced point.

### 3.3 Historical Pareto plots

These plots show observed mean or exploratory point estimates relative to the original MLP, under historical accounting conventions. They do not establish superiority, equivalence, a global Pareto frontier, or physical energy reduction. The original PNG is retained as historical evidence.

![Historical fixed-seed benchmark](../figures/historical-seed-benchmark.svg)

![Historical exploratory corrected points](../figures/historical-exploratory-corrected.svg)

## 4. Discussion

The architecture-matched test narrows the interpretation of the historical MLP comparison: lower modeled arithmetic cost comes at an accuracy cost that exceeds the prespecified tolerance in this experiment. Reporting this negative result prevents retrospective threshold changes. Further experiments require a new protocol and independent evaluation data; the locked test is not a tuning set.

1. **Sparsity is necessary but not sufficient.** Algorithmic sparsity only translates into real savings on event-driven/sparse hardware. On GPUs, sparse SNNs can be *more* expensive.
2. **T is a latency–accuracy–energy knob.** T=4 is a candidate based on one exploratory sweep; saturation is not established across seeds or architectures.
3. **Input encoding determines first-layer cost.** Dense inputs erase much of the SNN advantage; rate coding restores end-to-end event-driven computation.
4. **Readout matters.** Membrane-potential readout preserves continuous information lost by spike-count summation and improves accuracy.
5. **Regularization controls the Pareto trade-off.** The spike-rate penalty λ moves the model along an accuracy–sparsity frontier; λ=0.08 is a practical balance in this study.

## 5. Limitations

- **Statistical scope:** exploratory ablations are single-run; main benchmark has five fixed seeds and population SD. The paired 95% Student interval for SNN minus 6-epoch ANN accuracy is approximately [-0.32,+1.05] percentage points. Neither superiority nor equivalence is established.
- **Analytical energy model:** pJ/op constants are order-of-magnitude assumptions, not measurements on neuromorphic silicon.
- **CodeCarbon granularity:** estimates component energy at limited sampling granularity; this is not an instrumented whole-machine or chip electrical measurement.
- **Baseline scope:** v1 used an MLP; v2 uses the matched CNN, but quantized and sparse-aware ANN alternatives remain untested.
- **Small benchmark:** Fashion-MNIST only; results may not transfer to CIFAR-10, ImageNet, or event-based datasets.
- **Training budget:** 2–6 historical epochs; 20 matched v2 epochs. Equal epoch counts do not ensure equal training compute.
- **v2 inference:** paired seed CI assumes approximately normal independent differences, n=5, and does not quantify test-example sampling uncertainty. The margin is study-specific, chosen after observing a pilot but recorded before screening/test according to the archived plan.

## 6. Future Work

- Expand independent confirmation under a new prespecified protocol, not by tuning on the locked test.
- Include quantized/sparse-aware ANN baselines and physical energy measurements.
- Sweep λ to trace the full Pareto front; try L1-on-spikes per layer.
- Evaluate latency/TTFS coding and surrogate-gradient variants.
- Validate on N-MNIST / DVS Gesture and on neuromorphic simulators (Intel Lava/Loihi) or MCU runtimes.

## 7. Reproducibility

- Code/notebook: `notebook/Exp01_ANN_vs_SNN_Energy.ipynb` (Experiments 1–9, Colab-ready).
- Dependencies: `requirements.txt` (PyTorch, torchvision, snnTorch, CodeCarbon, matplotlib, numpy).
- Platform: Google Colab Tesla T4 GPU (or equivalent CUDA GPU).

## References

- Sorbaro et al. (2020). Optimizing the energy consumption of spiking neural networks for neuromorphic applications. DOI: 10.3389/fnins.2020.00662.
- Horowitz (2014). Computing’s energy problem. DOI: 10.1109/ISSCC.2014.6757323.
- NeuroBench (2025). A framework for benchmarking neuromorphic computing algorithms and systems. DOI: 10.1038/s41467-025-56739-4.

[1] Eshraghian, J. K., et al. (2023). *Training Spiking Neural Networks Using Lessons From Deep Learning*. Proceedings of the IEEE. arXiv:2109.12894.

[2] Davies, M., et al. (2018). *Loihi: A Neuromorphic Manycore Processor with On-Chip Learning*. IEEE Micro.

[3] Yao, M., et al. (2023). *Spike-driven Transformer*. NeurIPS.

[4] Schmidt, V., et al. (2021). *CodeCarbon: Estimate and Track Carbon Emissions from Machine Learning Computing*. https://mlco2.github.io/codecarbon/

[5] snnTorch Documentation. https://snntorch.readthedocs.io/

[6] Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.

## v2.3 archive and CPU reproducibility

See the [verified result archive](../docs/research-v2.3.md), [matched-architecture audit](../docs/audit-v2.1.md), [editable architecture](../docs/architecture-v2.md), [related-work comparison](../docs/literature-v2.md) and [locked protocol](../docs/research-v2.md). The original run saved its metrics and checkpoints before postprocessing failed. CPU recovery produced the paired statistics and SVG without retraining. No DOI or release is claimed.
