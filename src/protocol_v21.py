"""Protocol identity and validation-only selection, independent of ML libraries."""
from hashlib import sha256
import json
import math
from pathlib import Path
import os
import tempfile

SCHEMA = "research-v2.1"
MODES = ("cnn", "snn_none", "snn_uniform", "snn_energy")
PROTOCOL_KEYS = ("dataset", "split_seed", "epochs", "batch_size", "widths", "mac_pj", "ac_pj")

def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def protocol_settings(args):
    return {key: getattr(args, key) for key in PROTOCOL_KEYS}

def check_config(cfg):
    if set(cfg) != {"mode", "steps", "lambda", "lr"}:
        raise ValueError("Configuration must have mode, steps, lambda, lr")
    if (cfg["mode"] not in MODES or type(cfg["steps"]) is not int or cfg["steps"] < 1
            or not math.isfinite(cfg["lambda"]) or cfg["lambda"] < 0
            or not math.isfinite(cfg["lr"]) or cfg["lr"] <= 0):
        raise ValueError("Invalid hyperparameters")
    if cfg["mode"] in ("cnn", "snn_none") and cfg["lambda"] != 0:
        raise ValueError("Unregularized modes require lambda=0")
    if cfg["mode"] == "cnn" and cfg["steps"] != 1:
        raise ValueError("CNN requires steps=1")
    return cfg

def lock_from_validation(data, indices, raw_sha):
    if (data.get("source") != "trained_runs" or data.get("schema") != SCHEMA
            or data.get("protocol", {}).get("phase") != "validation"):
        raise ValueError("A completed v2.1 validation result is required")
    rows = data["summaries"]
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(rows) for i in indices):
        raise ValueError("Invalid or duplicate selected indices")
    cfgs = [check_config(rows[i]["config"]) for i in indices]
    if sum(c["mode"] == "cnn" for c in cfgs) != 1 or len(cfgs)<2:
        raise ValueError("Select exactly one CNN reference and at least one SNN")
    validation_seeds = data["protocol"]["seeds"]
    for i in indices:
        if rows[i]["n"] != len(validation_seeds):
            raise ValueError("Incomplete selected configuration")
        seeds=[r["seed"] for r in data["runs"] if r["config"] == rows[i]["config"]]
        if sorted(seeds) != sorted(validation_seeds):
            raise ValueError("Missing or duplicate seed in selected configuration")
    return {"schema": SCHEMA, "validation_sha256": raw_sha,
            "settings": {k: data["protocol"][k] for k in PROTOCOL_KEYS},
            "split_sha256": data["split_sha256"], "code_sha256": data["code_sha256"],
            "validation_seeds": validation_seeds, "indices": indices, "configs": cfgs}

def check_lock(lock, settings, split_sha, code_sha, seeds):
    if lock.get("schema") != SCHEMA or lock.get("settings") != settings:
        raise ValueError("Test settings differ from locked validation protocol")
    if lock["split_sha256"] != split_sha or lock["code_sha256"] != code_sha:
        raise ValueError("Test split or code differs from locked validation protocol")
    if set(seeds) & set(lock["validation_seeds"]):
        raise ValueError("Confirmation seeds must not overlap validation seeds")
    cfgs = [check_config(c) for c in lock["configs"]]
    if sum(c["mode"] == "cnn" for c in cfgs) != 1 or len(cfgs)<2 or len({digest(c) for c in cfgs}) != len(cfgs):
        raise ValueError("Invalid locked model selection")
    return cfgs
