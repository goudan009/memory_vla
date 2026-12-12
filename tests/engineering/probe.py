"""Minimal real script-mode smoke probe; no model/data/GPU access."""
import argparse
import json
import os
import time
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--sleep",type=int,default=0,choices=range(0,61))
    a = p.parse_args()
    print("engineering smoke started",flush=True)
    time.sleep(a.sleep)
    out = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    (out / "metrics.json").write_text(json.dumps({"count": a.count, "sum": sum(range(a.count))}))
    print("engineering smoke passed")
