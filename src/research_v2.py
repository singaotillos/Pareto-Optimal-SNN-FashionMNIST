"""Controlled ANN/SNN experiments. Selection on validation; locked test separately.

Run from repository root: python -m src.research_v2 --help
No measurements or model-quality claims are generated without training.
"""
from __future__ import annotations
import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path
import hashlib
import math
from .protocol_v21 import SCHEMA, digest, atomic_json, protocol_settings, check_config, check_lock
from .checkpoints_v21 import save_checkpoint, restore_checkpoint

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import torchvision
import snntorch as snn
from snntorch import surrogate
from .energy import Costs, pareto_indices

MODELS = ("cnn", "snn_none", "snn_uniform", "snn_energy")

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def stratified_indices(targets, fraction, seed):
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in np.unique(targets):
        ids = rng.permutation(np.flatnonzero(targets == label))
        n = round(len(ids) * fraction)
        if not 0 < n < len(ids):
            raise ValueError("Each class requires training and validation samples")
        val.extend(ids[:n].tolist())
        train.extend(ids[n:].tolist())
    return sorted(train), sorted(val)

class CompactCNN(nn.Module):
    def __init__(self, channels=1, size=28, widths=(8, 16)):
        super().__init__()
        a, b = widths
        self.conv1 = nn.Conv2d(channels, a, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(a)
        self.conv2 = nn.Conv2d(a, b, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(b)
        self.fc = nn.Linear(b * (size // 4)**2, 10)
        self.macs1 = a * channels * 9 * size**2
        self.macs2 = b * a * 9 * (size // 2)**2
        self.macs3 = self.fc.in_features * self.fc.out_features

    def stage1(self, x):
        return F.max_pool2d(self.bn1(self.conv1(x)), 2)

    def stage2(self, x):
        return F.max_pool2d(self.bn2(self.conv2(x)), 2)

    def forward(self, x):
        h1 = F.relu(self.stage1(x))
        h2 = F.relu(self.stage2(h1))
        return self.fc(h2.flatten(1)), None

class CompactSNN(CompactCNN):
    def __init__(self, channels=1, size=28, widths=(8, 16), steps=4):
        super().__init__(channels, size, widths)
        self.steps = steps
        self.lif1 = snn.Leaky(beta=0.85, spike_grad=surrogate.fast_sigmoid())
        self.lif2 = snn.Leaky(beta=0.85, spike_grad=surrogate.fast_sigmoid())
        # Non-spiking leaky accumulator, explicitly without threshold/reset.
        # Valid fanout per spike (padding positions do not receive real spikes).
        spatial = size // 2
        fanout = F.conv_transpose2d(torch.ones(1, widths[1], spatial, spatial),
                                    torch.ones(widths[1], widths[0], 3, 3),
                                    padding=1)
        self.register_buffer("fanout", fanout, persistent=False)

    def forward(self, x):
        static = self.stage1(x)
        m1 = torch.zeros_like(static)
        m2 = None
        out = x.new_zeros((x.shape[0], 10))
        rates1, rates2, ac2, ac3 = [], [], [], []
        for _ in range(self.steps):
            s1, m1 = self.lif1(static, m1)
            current = self.stage2(s1)
            if m2 is None:
                m2 = torch.zeros_like(current)
            s2, m2 = self.lif2(current, m2)
            out = .9 * out + self.fc(s2.flatten(1))
            rates1.append(s1.mean())
            rates2.append(s2.mean())
            ac2.append((s1 * self.fanout).sum() / x.shape[0])
            ac3.append(s2.sum() * self.fc.out_features / x.shape[0])
        return out, {"r1": torch.stack(rates1).mean(),
                     "r2": torch.stack(rates2).mean(),
                     "ac2": torch.stack(ac2).sum(),
                     "ac3": torch.stack(ac3).sum()}

def loss_for(model, logits, target, activity, mode, lam, costs):
    loss = F.cross_entropy(logits, target)
    if mode == "snn_uniform":
        return loss + lam * (activity["r1"] + activity["r2"])
    if mode == "snn_energy":
        # Constant first-layer MAC omitted from loss: it has no gradient.
        # Normalize AC proxy by dense matched CNN arithmetic cost.
        denom = (model.macs1 + model.macs2 + model.macs3) * costs.mac_pj
        return loss + lam * costs.ac_pj * (activity["ac2"] + activity["ac3"]) / denom
    return loss

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

@torch.no_grad()
def evaluate(model, loader, device, costs):
    model.eval()
    n = correct = 0
    accum = dict(r1=0., r2=0., ac2=0., ac3=0.)
    # Forward-only batch timing; transfer and metric overhead excluded.
    elapsed = 0.
    # Warm the forward path using one batch. Metrics are still computed over
    # every evaluation sample, including that batch in the subsequent loop.
    warm = next(iter(loader), None)
    if warm is not None:
        model(warm[0].to(device))
        sync(device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        sync(device)
        start = time.perf_counter()
        logits, activity = model(x)
        sync(device)
        elapsed += time.perf_counter() - start
        batch = len(y)
        n += batch
        correct += (logits.argmax(1) == y).sum().item()
        if activity is not None:
            for key in accum:
                accum[key] += activity[key].item() * batch
    if not n:
        raise ValueError("Empty evaluation set")
    d = {k: v / n for k, v in accum.items()}
    is_snn = isinstance(model, CompactSNN)
    macs = model.macs1 if is_snn else model.macs1 + model.macs2 + model.macs3
    acs = d["ac2"] + d["ac3"] if is_snn else 0
    return {"accuracy_pct": 100 * correct / n, "samples": n,
            "nominal_macs": macs, "effective_acs": acs,
            "arithmetic_proxy_uj": costs.energy_uj(macs, acs),
            "r1": d["r1"] if is_snn else None,
            "r2": d["r2"] if is_snn else None,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "forward_ms_per_image": elapsed * 1000 / n}

def configs(args):
    rates = args.lrs or [args.lr]
    grid = [{"mode": m, "steps": t, "lambda": lam, "lr": lr}
            for m in args.models
            for t in ([1] if m == "cnn" else args.steps)
            for lam in ([0.] if m in ("cnn", "snn_none") else args.lambdas)
            for lr in rates]
    for cfg in grid:
        check_config(cfg)
    if len({digest(c) for c in grid}) != len(grid):
        raise ValueError("Duplicate configurations")
    return grid

def source_hash():
    root=Path(__file__).parent
    h=hashlib.sha256()
    for name in ("research_v2.py", "energy.py", "protocol_v21.py", "checkpoints_v21.py"):
        h.update(name.encode())
        h.update((root/name).read_bytes())
    return h.hexdigest()

def run_one(model, loader, eval_loader, optimizer, generator, cfg, seed, args,
            device, costs, checkpoint, identity):
    history=[]
    if checkpoint.exists():
        if not args.resume:
            raise FileExistsError(f"Checkpoint exists: {checkpoint}; use --resume")
        history, result=restore_checkpoint(checkpoint,identity,model,optimizer,generator)
        if result is not None:
            return result
    if len(history)>args.epochs:
        raise ValueError("Checkpoint epoch exceeds target")
    for epoch in range(len(history),args.epochs):
        model.train()
        n,total_loss=0,0.
        start=time.perf_counter()
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits,activity=model(x)
            loss=loss_for(model,logits,y,activity,cfg["mode"],cfg["lambda"],costs)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item()*len(y)
            n += len(y)
        sync(device)
        entry={"epoch":epoch+1,"loss":total_loss/n,"seconds":time.perf_counter()-start}
        history.append(entry)
        save_checkpoint(checkpoint,identity,model,optimizer,generator,history)
        print(cfg,seed,entry,flush=True)
    metrics=evaluate(model,eval_loader,device,costs)
    result={"config":cfg,"seed":seed,"training_loss":[h["loss"] for h in history],
            "epoch_log":history,**metrics}
    save_checkpoint(checkpoint,identity,model,optimizer,generator,history,result)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["fashion", "cifar10"], default="fashion")
    p.add_argument("--data-root", default="data")
    p.add_argument("--phase", choices=["validation", "test"], default="validation")
    p.add_argument("--locked-config", help="Protocol lock generated from validation by src.lock_v2")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--steps", nargs="+", type=int, default=[4])
    p.add_argument("--lambdas", nargs="+", type=float, default=[.08])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026, 7, 999])
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--lrs", nargs="+", type=float, help="Validation LR grid, same budget per family")
    p.add_argument("--checkpoint-dir", default="artifacts/v2-checkpoints")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--require-cuda", action="store_true", help="Fail rather than silently use CPU")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--mac-pj", type=float, default=4.6)
    p.add_argument("--ac-pj", type=float, default=.9)
    p.add_argument("--widths", nargs=2, type=int, default=[8, 16])
    p.add_argument("--out", default="results/v2_validation.json")
    args = p.parse_args()
    if (min(args.steps + args.widths + [args.epochs, args.batch_size]) < 1
            or any(not math.isfinite(x) or x < 0 for x in args.lambdas)
            or any(not math.isfinite(x) or x <= 0 for x in (args.lrs or [args.lr]))
            or len(set(args.seeds)) != len(args.seeds)):
        p.error("Positive dimensions, learning rate, unique seeds and nonnegative lambdas required")
    if args.phase == "test" and not args.locked_config:
        p.error("Final test requires --locked-config chosen on validation")
    if args.phase == "test" and args.out == "results/v2_validation.json":
        p.error("Supply a distinct --out for final test")
    out=Path(args.out)
    if out.name in {"seed_benchmark.json", "seed_benchmark_rerun.json"}:
        p.error("Historical result filenames are reserved")
    if out.exists():
        p.error("Final results already exist; choose another output path")
    if args.phase == "validation" and args.locked_config:
        p.error("A lock is only used for final test")
    if args.phase == "test" and args.lrs:
        p.error("Do not sweep learning rates on the test set")
    costs = Costs(args.mac_pj, args.ac_pj)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        p.error("CUDA required but unavailable")
    cls, channels, size = (datasets.FashionMNIST, 1, 28) if args.dataset == "fashion" else (datasets.CIFAR10, 3, 32)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,)*channels, (.5,)*channels)])
    data = cls(args.data_root, train=True, download=True, transform=transform)
    train_ids, val_ids = stratified_indices(data.targets, 1/6, args.split_seed)
    split_sha=hashlib.sha256(json.dumps([train_ids,val_ids]).encode()).hexdigest()
    code_sha=source_hash()
    settings=protocol_settings(args)
    lock=None
    if args.phase=="test":
        lock=json.loads(Path(args.locked_config).read_text())
        grid=check_lock(lock,settings,split_sha,code_sha,args.seeds)
    else:
        grid=configs(args)
    versions={"python":platform.python_version(), "torch":str(torch.__version__),
              "torchvision":str(torchvision.__version__), "snntorch":str(snn.__version__),
              "numpy":str(np.__version__), "cuda":torch.version.cuda}
    gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None
    train = Subset(data, train_ids)
    eval_data = Subset(data, val_ids)
    if args.phase == "test":
        # Retain same training split and fixed budget for comparable protocol.
        eval_data = cls(args.data_root, train=False, download=True, transform=transform)
    loader_eval = DataLoader(eval_data, batch_size=args.batch_size, shuffle=False)
    runs = []
    for cfg in grid:
        for seed in args.seeds:
            seed_all(seed)
            # Separate data-loader RNG means identical order for matched seeds.
            generator = torch.Generator().manual_seed(seed)
            loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
            kwargs = dict(channels=channels, size=size, widths=tuple(args.widths))
            model = (CompactCNN(**kwargs) if cfg["mode"] == "cnn" else
                     CompactSNN(**kwargs, steps=cfg["steps"])).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
            identity={"schema":SCHEMA,"settings":settings,"config":cfg,"seed":seed,
                      "phase":args.phase,"split_sha256":split_sha,"code_sha256":code_sha,
                      "versions":versions,"device":str(device),"gpu":gpu,
                      "lock_sha256":digest(lock) if lock else None}
            checkpoint=Path(args.checkpoint_dir)/f'{digest(identity)}.pt'
            metrics=run_one(model,loader,loader_eval,opt,generator,cfg,seed,args,
                            device,costs,checkpoint,identity)
            runs.append(metrics)
            print(cfg,seed,metrics,flush=True)
    summaries = []
    for cfg in grid:
        rows = [r for r in runs if r["config"] == cfg]
        result = {"config": cfg, "n": len(rows)}
        for key in ("accuracy_pct", "arithmetic_proxy_uj", "forward_ms_per_image"):
            vals = [r[key] for r in rows]
            result[key] = {"mean": statistics.mean(vals),
                           "sample_std": statistics.stdev(vals) if len(vals)>1 else None}
        summaries.append(result)
    indices = pareto_indices((r["accuracy_pct"]["mean"], r["arithmetic_proxy_uj"]["mean"]) for r in summaries)
    atomic_json(args.out, {"schema": SCHEMA, "protocol": vars(args), "source": "trained_runs",
               "versions": versions, "device": str(device), "gpu": gpu,
               "split_sha256": split_sha, "code_sha256": code_sha,
               "locked_config": lock,
               "n_train": len(train_ids), "n_validation": len(val_ids),
               "runs": runs, "summaries": summaries, "pareto_indices": indices})

if __name__ == "__main__":
    main()
