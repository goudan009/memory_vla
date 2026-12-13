import os,sys
from pathlib import Path
print("CWD",os.getcwd())
print("FILE",__file__)
print("SYS_PATH",sys.path)
for p in [Path.cwd(),Path("/source"),Path("/workspace"),Path("/repo"),Path("/app")]:
    print("PATH",str(p),p.exists(),[x.name for x in list(p.iterdir())[:30]] if p.exists() else [])
