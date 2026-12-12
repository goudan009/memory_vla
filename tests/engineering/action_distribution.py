"""Bounded deterministic Task40 action statistics, not full dataset normalization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["train","validation"],required=True)
    a=p.parse_args()
    root=Path(os.environ["MEMORY_VLA_INPUT_DIR"])
    meta=json.loads((root/"data_manifest.json").read_text())
    view=(root/a.split).resolve(strict=True)
    info=meta["views"][a.split]
    names=[k for k in sorted(info["files"]) if k.startswith("data/") and k.endswith(".parquet")]
    if not names:
        raise ValueError("no registered action parquet")
    blocks=[]
    selected=[]
    for rel in names[:2]:
        path=(view/rel).resolve(strict=True)
        if not path.is_relative_to(view) or not path.is_file():
            raise ValueError("invalid manifest path")
        h=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):
                h.update(chunk)
        if h.hexdigest()!=info["files"][rel]:
            raise ValueError("manifest checksum mismatch")
        f=pq.ParquetFile(path)
        remaining=8192
        rows=0
        for batch in f.iter_batches(batch_size=2048,columns=["action"]):
            block=np.asarray(batch.column(0).to_pylist(),dtype=np.float64)[:remaining]
            if block.ndim!=2 or block.shape[1]!=23:
                raise ValueError("expected native action dimension 23")
            if not np.isfinite(block).all():
                raise ValueError("non-finite action")
            blocks.append(block)
            rows+=len(block)
            remaining-=len(block)
            if remaining<=0:
                break
        selected.append(dict(path=rel,rows=rows,total_rows=f.metadata.num_rows,sha256=h.hexdigest()))
    x=np.concatenate(blocks,axis=0)
    if not len(x):
        raise ValueError("empty action sample")
    q=np.quantile(x,[.01,.5,.99],axis=0)
    rows=[dict(index=i,mean=float(x[:,i].mean()),std=float(x[:,i].std()),
        minimum=float(x[:,i].min()),maximum=float(x[:,i].max()),q01=float(q[0,i]),
        median=float(q[1,i]),q99=float(q[2,i]),near_zero_fraction=float((np.abs(x[:,i])<=1e-6).mean()))
        for i in range(23)]
    out=dict(schema="sampled-action-distribution-v1",split=a.split,sampled_rows=len(x),
        action_dim=23,files=selected,available_files=len(names),scope="first two sorted parquet files, first 8192 rows each",
        full_dataset=False,normalization_recomputed=False,channels=rows)
    (Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"distribution.json").write_text(json.dumps(out,allow_nan=False))
    print(json.dumps({k:v for k,v in out.items() if k!="channels"}))

if __name__=="__main__":
    main()
