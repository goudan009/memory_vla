"""CPU-only template preview. No user data or GPU dependencies."""
from pathlib import Path
import json,base64,gzip,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workbench.artifacts.research_memoryvla_reference import memoryvla_reference
from workbench.artifacts.research_diagram_elements import graph_svg,weights_svg
from workbench.artifacts.research_math_elements import math_steps_svg
p=memoryvla_reference()
# The receipt is compressed because the native SVG contains repeated primitives.
data={"diagram":graph_svg(p["graph"]),"annotation":weights_svg(p["weights"]),"principles":math_steps_svg(p["formula_steps"])}
encoded=base64.b64encode(gzip.compress(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode(),mtime=0)).decode()
print("PREVIEW_GZIP_B64="+encoded)
