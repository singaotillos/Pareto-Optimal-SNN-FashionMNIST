"""Create an explicit lock from completed validation results (never test data)."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from .protocol_v21 import atomic_json, lock_from_validation

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True)
    args=p.parse_args()
    if Path(args.out).exists():
        p.error("Lock already exists; use a new path")
    raw=Path(args.results).read_bytes()
    lock=lock_from_validation(json.loads(raw),args.indices,sha256(raw).hexdigest())
    atomic_json(args.out,lock)
    print(json.dumps(lock,indent=2))

if __name__ == "__main__":
    main()
