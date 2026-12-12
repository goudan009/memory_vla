"""Synthetic PNG and real CPU Torch autograd engineering smoke, not a research result."""
import json
import os
from pathlib import Path
import struct
import zlib
import torch

def chunk(kind,body):
    return struct.pack(">I",len(body))+kind+body+struct.pack(">I",zlib.crc32(kind+body)&0xffffffff)

def main():
    out=Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    x=torch.tensor([1.,2.,3.],requires_grad=True)
    y=(x*x).sum()
    y.backward()
    assert x.grad.tolist()==[2.,4.,6.]
    assert not torch.cuda.is_available()
    (out/"torch.json").write_text(json.dumps(dict(torch_version=torch.__version__,loss=y.item(),
        gradient=x.grad.tolist(),device=str(x.device),cuda_visible=torch.cuda.is_available())))
    w,h=96,64
    pixels=b"".join(b"\x00"+bytes(c for i in range(w) for c in
            ((30,90,170) if i<w//2 else (240,180,40))) for j in range(h))
    png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(pixels))+chunk(b"IEND",b"")
    (out/"frame.png").write_bytes(png)
    print("CPU Torch and synthetic PNG smoke passed")

if __name__=="__main__":
    main()
