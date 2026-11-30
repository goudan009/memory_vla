"""Install an audited target-device preview receipt into an allocated catalog.

Run only with the device audit output or a manifest-verified Workbench transfer.
No source data or execution capability is created. Never overwrite a different
registry or receipt. The administrator supplies the actual device manifest hash.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
from .registry import StageRegistry
from .catalog import preview_from_audit


def install(registry_path, receipt_path, destination, *, device, manifest_sha256, write=False):
    payload=json.loads(Path(registry_path).read_text(encoding="utf-8"))
    registry=StageRegistry(payload)
    receipt=json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if (receipt.get("device")!=device or receipt.get("data_manifest_sha256")!=manifest_sha256
            or receipt.get("provenance")!="target_device_native_cpu_and_raw_action_video_audit"
            or receipt.get("execution_verified") is not False):
        raise ValueError("target-device audit receipt identity mismatch")
    for field in ("audit_sha256","native_report_sha256"):
        value=receipt.get(field,"")
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("target-device audit evidence digest required")
    preview_from_audit(registry,list(registry.ids),receipt,device,1)
    root=Path(destination).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("allocate catalog directory through resource management")
    values={f"task{registry.task_id:03d}.json":payload,
            f"task{registry.task_id:03d}.{device}.sampling.json":receipt}
    for name,value in values.items():
        target=root/name
        if target.is_symlink() or (target.exists() and json.loads(target.read_text())!=value):
            raise ValueError("catalog artifact conflict: "+name)
    if write:
        for name,value in values.items():
            target=root/name
            if target.exists():
                continue
            fd,tmp=tempfile.mkstemp(dir=root,prefix=".device-catalog-")
            try:
                with os.fdopen(fd,"w",encoding="utf-8") as stream:
                    json.dump(value,stream,ensure_ascii=False,allow_nan=False)
                os.link(tmp,target)
            finally:
                os.unlink(tmp)
    return dict(state="installed" if write else "preview",device=device,
                registry_sha256=registry.sha256,data_manifest_sha256=manifest_sha256,
                files=[str(root/name) for name in values],execution_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("registry","receipt","destination","manifest-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--device",choices=("a100","local","a6000"),required=True)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    print(json.dumps(install(a.registry,a.receipt,a.destination,device=a.device,
        manifest_sha256=a.manifest_sha256,write=a.write),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
