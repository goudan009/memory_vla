"""Diagnose the formula renderer and available vertical space, CPU only."""
import sys,io,zipfile,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import matplotlib
from workbench.artifacts.research_derivation import fk_example,layout_panel
from workbench.artifacts.research_math_elements import math_box
from workbench.artifacts.research_html_templates import render
PNG=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jM1sAAAAASUVORK5CYII=")
root=Path("/tmp/derivation-preview");root.mkdir(exist_ok=True)
b=io.BytesIO()
with zipfile.ZipFile(b,"w") as z:
    for n in ("[Content_Types].xml","ppt/presentation.xml","ppt/_rels/presentation.xml.rels"):z.writestr(n,"<x/>")
    for i in (1,2,3):z.writestr(f"ppt/media/image{i}.png",PNG)
(root/"reference.pptx").write_bytes(b.getvalue())
p=fk_example()
print("MATPLOTLIB",matplotlib.__version__)
for pt in (24,22,20,18,16):
    vals=[]
    for i,step in enumerate(p["steps"]):
        x=math_box({"tex":step["equation"]},pt)
        vals.append((round(x.width,1),round(x.above+x.below,1)))
    print("FORMULA_PT",pt,"BOXES",vals)
for show_intro in (True,False):
    for show_summary in (True,False):
        opts=dict(p,show_intro=show_intro,show_summary=show_summary)
        try:
            out=render(root,"derivation",opts)
            print("LAYOUT",show_intro,show_summary,out["content_bounds"],out["layout"]["formula_pt"],out["layout"]["regions"])
            (root/f"fk-{show_intro}-{show_summary}.html").write_text(out["html"],encoding="utf-8")
        except Exception as e:print("LAYOUT_FAIL",show_intro,show_summary,type(e).__name__,str(e))
