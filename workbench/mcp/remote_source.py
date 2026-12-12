"""Bounded committed Python source bundle for the existing A100 runner."""
import base64
import hashlib
from pathlib import Path
import re
from workbench.mcp.isolated_tests import git

SOURCE_ROOTS=("src","workbench","benchmarks","train","baselines","evaluation","tests/engineering","scripts","third_party")
MAX_SOURCE_BYTES=12*1024*1024
MAX_SOURCE_FILES=1800
MAX_SOURCE_FILE=1024*1024
SOURCE_PATH=re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.py")

def valid_source_name(name):
    return (isinstance(name,str) and SOURCE_PATH.fullmatch(name) is not None
            and all(p not in (".","..") and not p.startswith(".") for p in name.split("/"))
            and any(name.startswith(root+"/") for root in SOURCE_ROOTS))

def build(work,entry):
    work=Path(work).resolve(strict=True)
    names=git(work,"ls-files","-z","--",*SOURCE_ROOTS).split("\0")
    names=sorted(set(n for n in names if valid_source_name(n)))
    if entry not in names or len(names)>MAX_SOURCE_FILES:
        raise ValueError("entry absent or source file count exceeds budget")
    files={}
    size=0
    for name in names:
        path=work/name
        if path.resolve(strict=True)!=path or not path.is_file() or path.is_symlink():
            raise ValueError("unsafe source bundle member: "+name)
        if path.stat().st_size>MAX_SOURCE_FILE:
            raise ValueError("source file exceeds budget: "+name)
        raw=path.read_bytes()
        size+=len(raw)
        if size>MAX_SOURCE_BYTES:
            raise ValueError("source bundle exceeds budget")
        files[name]={"sha256":hashlib.sha256(raw).hexdigest(),"content":base64.b64encode(raw).decode("ascii")}
    return files
