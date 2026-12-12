"""Read actual registered B1K2026 data; no changes to the source data."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["train","validation"],required=True)
    a=p.parse_args()
    root=Path(os.environ["MEMORY_VLA_INPUT_DIR"])
    out=Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    meta=json.loads((root/"data_manifest.json").read_text())
    view=root/a.split
    info=meta["views"][a.split]
    rel=next(k for k in sorted(info["files"]) if k.startswith("data/") and k.endswith(".parquet"))
    path=(view/rel).resolve(strict=True)
    assert path.is_relative_to(view) and path.is_file()
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    assert h.hexdigest()==info["files"][rel]
    data={"split":a.split,"parquet":rel,"sha256_verified":True,"size":path.stat().st_size,
          "episodes":len(info["episodes"])}
    try:
        import pyarrow.parquet as pq
        f=pq.ParquetFile(path)
        b=next(f.iter_batches(batch_size=8,columns=["observation.state","action"]))
        data.update(rows=f.metadata.num_rows,sampled_rows=len(b),
            state_dim=len(b.column(0)[0].as_py()),action_dim=len(b.column(1)[0].as_py()))
    except ImportError as exc:
        data["parquet_runtime_error"]=str(exc)
    (out/"dataset.json").write_text(json.dumps(data))
    print(json.dumps(data))


if __name__=="__main__":
    main()
