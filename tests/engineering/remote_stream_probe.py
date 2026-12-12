"""Generic remote stream acceptance, no model, dataset or GPU."""
import argparse
import time
import os
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--seconds",type=int,default=8,choices=(8,30,60))
args=parser.parse_args()
print("REMOTE_STREAM_BEGIN",flush=True)
for i in range(args.seconds):
    print(f"REMOTE_STREAM_TICK {i}",flush=True)
    time.sleep(1)
print("REMOTE_STREAM_COMPLETE",flush=True)
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"stream.json").write_text('{"completed":true}')
