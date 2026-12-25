"""Atomic epoch-boundary checkpoints for trusted local training runs."""
from pathlib import Path
import os
import tempfile
import torch

def save_checkpoint(path, identity, model, optimizer, generator, history, result=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"identity": identity, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "loader_rng": generator.get_state(),
             "torch_rng": torch.get_rng_state(), "history": history, "result": result,
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    os.close(fd)
    try:
        torch.save(state,tmp)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def restore_checkpoint(path, identity, model, optimizer, generator):
    # Only own checkpoints; never deserialize arbitrary downloaded model files.
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["identity"] != identity:
        raise ValueError("Checkpoint identity mismatch: protocol, code, device, versions or seeds changed")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    generator.set_state(state["loader_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["history"],state["result"]
