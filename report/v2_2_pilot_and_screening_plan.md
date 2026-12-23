# v2.2 — GPU pilot and screening plan

## Observed pilot (exploratory, not confirmatory)

Colab Tesla T4, validation phase (50,000 training / 10,000 validation images), split seed 2026, training seed 42, 2 epochs, batch size 128, LR 0.001. Both models contain 9,146 trainable parameters.

Tested revision: `ffb4daae5b0693e0a899d22a30a6c09359c3da54`.
Code SHA-256: `10ef6dc437e8b64cd7829d2a03aa10e63e53316b58f3c27a3379e1e5afbf6937`.
Split SHA-256: `30f2e1e442d893745b12eddca151e422f82fd21ab9e04e8433c699c19ee8a126`.
Environment: Python 3.12.16, torch 2.5.1+cu121, torchvision 0.20.1+cu121, snntorch 0.9.1, numpy 1.26.4, CUDA 12.1.

| Metric | CNN | Energy SNN (T=4, lambda=0.08) |
|---|---:|---:|
| Validation accuracy (%) | 87.78 | 85.82 |
| Arithmetic proxy (µJ/image) | 1.334368 | 0.46386981108 |
| Nominal MACs | 290080 | 56448 |
| Effective ACs | 0 | 226898.9012 |
| GPU forward ms/image | 0.005081314099982137 | 0.05641493189997391 |
| Epoch 1 loss | 0.5109519921875 | 0.5596122269821167 |
| Epoch 2 loss | 0.33680033588409425 | 0.39475395067214963 |

Proxy reduction: approximately 65.24%; accuracy difference: -1.96 percentage points. GPU forward latency was approximately 11.1 times higher for SNN. The analytical proxy uses 4.6 pJ/MAC and 0.9 pJ/AC; it is not measured electrical energy. No variance or statistical inference is available from one seed. No final test set was used. The raw pilot.json and checkpoints remain on Drive; this report transcribes observed outputs, not a substitute for raw data.

## Prospective screening plan recorded before the full screen

The Colab cell recorded the plan before starting the screen, after the exploratory pilot was observed. No screening or final test results were used in choosing the threshold.

- Four modes: cnn, snn_none, snn_uniform, snn_energy.
- T=4 and lambda=0.08 for applicable SNN configurations.
- Five learning rates: 0.0001, 0.0005, 0.001, 0.002, 0.005.
- Three screening seeds: 42, 123, 2026; 20 epochs; 60 training runs in total.
- Accuracy margin: 1.0 percentage point, a strict working threshold proposed in the notebook before the pilot. It limits the allowed loss to 100 additional errors per 10,000 images; this is a methodological choice, not an established application requirement.
- Automatic selection: max CNN accuracy; lowest proxy SNN strictly below CNN proxy and within accuracy margin; ties higher accuracy then index.
- Confirmation seeds: 11, 19, 23, 31, 47.
- Pinned revision as above. Archive original validation JSON, selection report and lock before any final test. If no eligible candidate, stop before test rather than relaxing the margin.
- Checkpoints and resume enabled. The full screening cell was launched on the T4; completion and outcomes are pending. This report is not a claim of a completed screen or a release.

Existing historical results and main are not modified.
