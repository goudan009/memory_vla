"""Small real CUDA test; only allocates a few KiB and never loads a checkpoint."""
import json
import os
from pathlib import Path
import torch

def main():
    assert torch.cuda.is_available(), "CUDA unavailable in isolated runtime"
    assert torch.cuda.device_count()==1, "expected only selected CUDA device"
    x=torch.tensor([1.,2.,3.],device="cuda",requires_grad=True)
    y=(x*x).sum()
    y.backward()
    torch.cuda.synchronize()
    assert y.item()==14 and x.grad.cpu().tolist()==[2.,4.,6.]
    result=dict(torch_version=torch.__version__,device=torch.cuda.get_device_name(0),
        visible_devices=torch.cuda.device_count(),loss=y.item(),gradient=x.grad.cpu().tolist(),
        allocated_bytes=torch.cuda.memory_allocated(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"cuda.json").write_text(json.dumps(result))
    print(json.dumps(result))

if __name__=="__main__":
    main()
