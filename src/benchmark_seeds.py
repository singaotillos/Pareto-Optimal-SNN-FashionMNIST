"""Fixed-seed multi-run benchmark for the ANN baseline vs. Balanced Conv-SNN.

Runs on Fashion-MNIST and reports mean ± std for accuracy, estimated SOP energy,
and firing rates. Designed for Google Colab (T4) or a local CUDA/CPU machine.

Usage:
    python src/benchmark_seeds.py --seeds 42 123 2026 7 999 --epochs-ann 2 6 --epochs-snn 6
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import snntorch as snn
from snntorch import surrogate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ClassicANN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BalancedConvSNN(nn.Module):
    """Conv-SNN with membrane-potential readout and differentiable spike-rate penalty."""

    def __init__(self, num_steps: int = 4) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.lif1 = snn.Leaky(beta=0.85, spike_grad=surrogate.fast_sigmoid())

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.lif2 = snn.Leaky(beta=0.85, spike_grad=surrogate.fast_sigmoid())

        self.fc1 = nn.Linear(16 * 7 * 7, 10)
        self.lif3 = snn.Leaky(beta=0.9, threshold=1000.0)

    def forward(self, x: torch.Tensor):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        s1_tensor, s2_tensor = 0.0, 0.0

        cur1_static = self.bn1(self.conv1(x))
        for _ in range(self.num_steps):
            spk1, mem1 = self.lif1(F.max_pool2d(cur1_static, 2), mem1)
            s1_tensor = s1_tensor + spk1.mean()

            cur2 = F.max_pool2d(self.bn2(self.conv2(spk1)), 2)
            spk2, mem2 = self.lif2(cur2, mem2)
            s2_tensor = s2_tensor + spk2.mean()

            _, mem3 = self.lif3(self.fc1(spk2.view(spk2.size(0), -1)), mem3)

        return mem3, s1_tensor / self.num_steps, s2_tensor / self.num_steps


@dataclass
class RunResult:
    seed: int
    ann_accuracy_by_epochs: dict[int, float]
    snn_accuracy_pct: float
    snn_energy_uj: float
    snn_conv1_rate_pct: float
    snn_conv2_rate_pct: float


def train_ann(model, train_loader, device, epochs: int) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)
            opt.zero_grad()
            loss = crit(model(data), targets)
            loss.backward()
            opt.step()


def eval_ann(model, test_loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            correct += (model(data).argmax(1) == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / total


def train_snn(model, train_loader, device, epochs: int, lam: float) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)
            opt.zero_grad()
            out, r1, r2 = model(data)
            loss = crit(out, targets) + lam * (r1 + r2)
            loss.backward()
            opt.step()


def eval_snn(model, test_loader, device) -> tuple[float, float, float, float]:
    model.eval()
    correct = total = 0
    r1_list, r2_list = [], []
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            out, r1, r2 = model(data)
            r1_list.append(r1.item() * targets.size(0))
            r2_list.append(r2.item() * targets.size(0))
            correct += (out.argmax(1) == targets).sum().item()
            total += targets.size(0)
    acc = 100.0 * correct / total
    mr1, mr2 = float(sum(r1_list) / total), float(sum(r2_list) / total)
    # Analytical SOP energy (same assumption as notebook)
    ops_conv1 = (8 * 9 * 28 * 28) * 4.6e-6
    ops_conv2 = 4 * mr1 * (16 * 8 * 9 * 14 * 14) * 0.9e-6
    ops_fc1 = 4 * mr2 * (10 * 16 * 7 * 7) * 0.9e-6
    energy_uj = ops_conv1 + ops_conv2 + ops_fc1
    return acc, energy_uj, mr1 * 100.0, mr2 * 100.0


def summarize(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None, "min": float(np.min(values)), "max": float(np.max(values))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument(
        "--epochs-ann",
        type=int,
        nargs="+",
        default=[2, 6],
        help="ANN epoch budgets to evaluate (e.g. 2 for original baseline, 6 for iso-epoch comparison)",
    )
    parser.add_argument("--epochs-snn", type=int, default=6, help="SNN epochs (paper used 6)")
    parser.add_argument("--lambda-reg", type=float, default=0.08)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--out", default="results/seed_benchmark_rerun.json")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("Supply at least two distinct seeds for sample SD")
    ann_epoch_budgets = sorted(set(args.epochs_ann))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_data = datasets.FashionMNIST(root=args.data_root, train=True, download=True, transform=transform)
    test_data = datasets.FashionMNIST(root=args.data_root, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

    ann_energy_uj = (256 * 784 + 10 * 256) * 4.6e-6  # fixed by ANN architecture
    runs: list[RunResult] = []

    for seed in args.seeds:
        print(f"\n--- Seed {seed} ---")
        ann_accs: dict[int, float] = {}
        for epochs_ann in ann_epoch_budgets:
            set_seed(seed)
            ann = ClassicANN().to(device)
            train_ann(ann, train_loader, device, epochs=epochs_ann)
            ann_acc = eval_ann(ann, test_loader, device)
            ann_accs[epochs_ann] = ann_acc
            print(f"ANN ({epochs_ann} epochs) accuracy: {ann_acc:.2f}%")

        set_seed(seed)
        snn_model = BalancedConvSNN(num_steps=4).to(device)
        train_snn(snn_model, train_loader, device, epochs=args.epochs_snn, lam=args.lambda_reg)
        snn_acc, snn_energy, r1, r2 = eval_snn(snn_model, test_loader, device)
        print(
            f"Balanced Conv-SNN: acc={snn_acc:.2f}% energy={snn_energy:.3f} uJ "
            f"conv1={r1:.2f}% conv2={r2:.2f}%"
        )

        runs.append(RunResult(seed, ann_accs, snn_acc, snn_energy, r1, r2))

    ann_summary = {
        f"{epochs}_epochs": summarize([r.ann_accuracy_by_epochs[epochs] for r in runs])
        for epochs in ann_epoch_budgets
    }
    summary = {
        "config": {
            "seeds": args.seeds,
            "epochs_ann": ann_epoch_budgets,
            "epochs_snn": args.epochs_snn,
            "lambda_reg": args.lambda_reg,
            "device": str(device),
            "note": "Fixed-seed multi-run benchmark; GPU results may still vary slightly across hardware/drivers.",
        },
        "ann": {
            "accuracy_pct_by_epoch_budget": ann_summary,
            "energy_uj_analytical": ann_energy_uj,
        },
        "balanced_conv_snn": {
            "accuracy_pct": summarize([r.snn_accuracy_pct for r in runs]),
            "energy_uj_estimated": summarize([r.snn_energy_uj for r in runs]),
            "conv1_rate_pct": summarize([r.snn_conv1_rate_pct for r in runs]),
            "conv2_rate_pct": summarize([r.snn_conv2_rate_pct for r in runs]),
        },
        "runs": [asdict(r) for r in runs],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Summary (mean ± std) ===")
    for epochs in ann_epoch_budgets:
        s = ann_summary[f"{epochs}_epochs"]
        print(f"ANN ({epochs} epochs) accuracy: {s['mean']:.2f}% ± {s['std']:.2f}% | Energy: {ann_energy_uj:.3f} uJ (analytical)")
    s = summary["balanced_conv_snn"]
    print(f"Balanced Conv-SNN acc:    {s['accuracy_pct']['mean']:.2f}% ± {s['accuracy_pct']['std']:.2f}%")
    print(f"Balanced Conv-SNN energy: {s['energy_uj_estimated']['mean']:.3f} ± {s['energy_uj_estimated']['std']:.3f} uJ (estimated)")
    print(f"Conv1 / Conv2 rates:      {s['conv1_rate_pct']['mean']:.2f}% ± {s['conv1_rate_pct']['std']:.2f}% / {s['conv2_rate_pct']['mean']:.2f}% ± {s['conv2_rate_pct']['std']:.2f}%")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
