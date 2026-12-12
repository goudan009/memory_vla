"""Exact per-channel raw stored action quantiles across a registered split.
Not the statistics of transformed relative action chunks or checkpoint normalization.
"""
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
    total_expected=0
    for rel in names:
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
        rows=0
        for batch in f.iter_batches(batch_size=2048,columns=["action"]):
            block=np.asarray(batch.column(0).to_pylist(),dtype=np.float64)
            if block.ndim!=2 or block.shape[1]!=23:
                raise ValueError("expected native action dimension 23")
            if not np.isfinite(block).all():
                raise ValueError("non-finite action")
            blocks.append(block)
            rows+=len(block)
        if rows!=f.metadata.num_rows:
            raise ValueError("incomplete parquet scan")
        total_expected+=f.metadata.num_rows
        selected.append(dict(path=rel,rows=rows,total_rows=f.metadata.num_rows,sha256=h.hexdigest()))
    x=np.concatenate(blocks,axis=0)
    if len(x)!=total_expected:
        raise ValueError("incomplete split scan")
    if not len(x):
        raise ValueError("empty action sample")
    q=np.quantile(x,[.01,.5,.99],axis=0)
    rows=[dict(index=i,mean=float(x[:,i].mean()),std=float(x[:,i].std()),
        minimum=float(x[:,i].min()),maximum=float(x[:,i].max()),q01=float(q[0,i]),
        median=float(q[1,i]),q99=float(q[2,i]),near_zero_fraction=float((np.abs(x[:,i])<=1e-6).mean()))
        for i in range(23)]
    out=dict(schema="full-raw-action-distribution-v1",split=a.split,rows=len(x),
        action_dim=23,files=selected,available_files=len(names),scope="all manifest-listed data parquet rows of the selected split; stored raw action column",
        full_dataset=True,normalization_recomputed=False,action_representation="stored_raw",
        quantile_method="numpy linear",channels=rows)
    (Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"full_distribution.json").write_text(json.dumps(out,allow_nan=False))
    print(json.dumps({k:v for k,v in out.items() if k not in ("channels","files")}))

if __name__=="__main__":
    main()
