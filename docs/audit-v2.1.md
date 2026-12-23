# v2.1 scientific and implementation audit

| Control | Status / evidence |
|---|---|
| Iso-architecture | Shared convolution, BN, pooling and classifier; 9,146 trainable parameters each. Activation and temporal semantics differ. |
| Static input | Conv1/BN1/pooling cached once; test hooks check one execution vs T Conv2 executions and BN updates. |
| AC validity | Binary feature-map activity times exact valid fan-out (padding excluded); nominal dense MAC convention documented. |
| LR fairness | Same LR grid and seeds per family at fixed T and lambda; use separate validation-only ablations for other T/lambda. Equal epochs do not imply equal compute. |
| Leakage | Lock includes selected indices, source hash, original validation-file hash, settings, split hash and validation seeds. Test rejects changed protocol and overlapping seeds. Keep lock and original validation JSON immutable in version control before test. This is procedural, not tamper-proof. |
| Checkpoints | Atomic epoch-boundary serialization of model, optimizer, loader/torch RNGs, epoch losses and completed result; matching identity includes device and library versions. Same environment required; no mid-epoch or guaranteed cross-GPU bitwise recovery. |
| Statistics | Pair by seed; choose tolerance and primary candidate before test. Report CI and sample SD, not significance inferred from SD overlap. |
| Plot | Historical exploratory and five-seed data plotted separately from JSON; no new model results. Pareto membership conditional on configurations and proxy, not global optimality. |
| Physical evidence | None new. Historical CodeCarbon estimates are not instrumented electrical measurements. GPU kernels are dense; proxy excludes memory, routing, pooling, BN and LIF. |
| Originality | Targeted related-work comparison; activity/energy regularization has prior art. Claims limited to evaluated configuration and protocol. |

## Before v2.2
- Decide scientifically justified noninferiority margin and primary SNN comparison.
- Run a short pilot, then the prespecified LR grid. Match training and split settings.
- Save raw results, lock file, environment, code revision and checkpoints; inspect validation only.
- Run a fresh-seed confirmation once. Record hardware, failure/restart history and uncertainty.
- Treat physical energy characterization and external dataset confirmation as separate milestones. No release or DOI until evidence is ready.

## Repository metadata proposal

Description: Reproducible accuracy–arithmetic-energy trade-offs for compact spiking and matched convolutional networks on Fashion-MNIST.

Topics: `spiking-neural-networks`, `neuromorphic-computing`, `green-ai`, `snntorch`, `fashion-mnist`, `pareto-optimization`, `reproducible-research`.
