"""CPU-only smoke check without pytest bootstrap."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from workbench.artifacts.research_math_elements import math_box,math_steps_svg
from workbench.artifacts.research_memoryvla_reference import memoryvla_reference
from workbench.artifacts.research_adaptive_layout import formula_panel
from workbench.artifacts.research_pptx import checked_svg
import matplotlib
p=memoryvla_reference()
source=math_steps_svg(p["formula_steps"])
checked_svg(source)
result,meta=formula_panel(source,p["formula_steps"],916,130)
checked_svg(result)
assert meta["formula_pt"]%2==0 and "<path" in result and "textLength" not in result
assert math_box({"matrix":[["a","b"],["c","d"]]}).width>0
assert math_box({"row":["δp = ",{"frac":["∂f","∂q"]}," δq"]}).width>0
print("PASS: matplotlib",matplotlib.__version__,"STIX TeX reference, matrix, legacy expression and adaptive formula panel",meta)
