"""Minimal real script-mode smoke probe; no model/data/GPU access."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True)
    a = p.parse_args()
    out = Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    (out / "metrics.json").write_text(json.dumps({"count": a.count, "sum": sum(range(a.count))}))
    print("engineering smoke passed")
