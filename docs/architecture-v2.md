# Matched architecture — Fashion-MNIST

Both networks have 9,146 trainable parameters (including bias and BatchNorm affine parameters). Shapes exclude batch dimension. The historic Balanced Conv-SNN motivates the new implementation, but this diagram describes the **v2** architecture, not a reconstruction of historical checkpoints.

```mermaid
flowchart TD
    X["Image 1 × 28 × 28"] --> C["Conv 3×3, 8 + BN + MaxPool 2×2: 8 × 14 × 14"]
    C --> A["CNN: ReLU"]
    C --> L["SNN: cached static current"]
    A --> B["Conv 3×3, 16 + BN + MaxPool: 16 × 7 × 7"]
    B --> R["ReLU"]
    R --> F["Flatten 784 → Linear 10"]
    F --> O["10 logits"]
    L --> T["LIF 1: state m1, spikes s1"]
    T --> Q["Conv 3×3, 16 + shared BN + MaxPool: 16 × 7 × 7"]
    Q --> S["LIF 2: state m2, spikes s2"]
    S --> H["Flatten 784 → Linear 10"]
    H --> P["Leaky readout u(t) = 0.9 u(t−1) + FC(s2)"]
    P --> V["Final logits u(T)"]
    P -. "Repeat T steps; carry m1, m2, u" .-> T
```

| Stage | Trainable parameters | CNN arithmetic | SNN arithmetic proxy |
|---|---:|---|---|
| Conv1 + BN1 | 80 + 16 | 56,448 nominal MAC | 56,448 nominal MAC once |
| Conv2 + BN2 | 1,168 + 32 | 225,792 nominal MAC | Valid spike fan-out AC at each step |
| Linear | 7,850 | 7,840 MAC | 10 AC per active input spike per step |
| LIF/readout | 0 | — | Unpriced dynamics |
| Total | 9,146 | 290,080 nominal MAC | MAC + actual valid AC |

BN1 is evaluated once per batch, including during training. BN2 is shared across time and updates running statistics T times per training batch; this is a deliberate architectural choice, not equivalent to time-specific BN. BN2, pooling, bias adds, membrane state and memory are excluded from the arithmetic proxy. Simulation still uses dense convolution kernels.
