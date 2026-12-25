# Scientific audit corrections

The original v1 benchmark JSON is immutable historical evidence. The single-run
plot is historical; do not use it as a corrected energy frontier.

## Corrected standard MLP SNN energy
For continuous input, each dense first-layer evaluation contains 200,704
MACs, not ACs. With the historical reported firing rates and 4.6 pJ/MAC,
0.9 pJ/AC, recomputed estimates (not new experiments) are:

| T | Historical firing rate | Corrected uncached proxy (µJ/image) |
|---:|---:|---:|
| 2 | 42.73% | 1.848446 |
| 4 | 32.45% | 3.695944 |
| 10 | 26.60% | 9.238513 |

T=4 would be 0.926229 µJ/image if the first layer were cached once; this
is an alternative analytical scenario, not the original implementation.
The balanced Conv-SNN already counts its dense first convolution once as MACs.
The notebook now generates the sweep and plot from current execution values.

## Statistics from historical five-seed JSON
Sample SD rather than population SD is appropriate for describing variability
across stochastic training runs. Paired Student intervals assume independent
seed differences and approximate normality; they are exploratory and do not
account for model selection or test-example sampling.

| Comparison | Mean difference (percentage points) | paired 95% CI |
|---|---:|---:|
| SNN minus ANN 2 epochs | 2.12 | [1.49, 2.75] |
| SNN minus ANN 6 epochs | 0.366 | [-0.319, 1.051] |

The six-epoch comparison does not establish superiority or equivalence.
The original JSON used population SD; retain that fact in any citation.
New historical-script reruns weight spike rates by sample count and use sample
SD, and write to a separate file. No historical results were overwritten.
The historical CNN comparison was not capacity-matched, and repeated
test-set consultation may bias hyperparameter selection. See research-v2.md.
