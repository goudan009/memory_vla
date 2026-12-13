from itertools import product
import pytest
from workbench.artifacts.research_derivation import fk_example,layout_panel
from workbench.artifacts.research_pptx import checked_svg

def test_formula_first_and_optional_regions():
    p=fk_example()
    for sym,diag in product((False,True),repeat=2):
        panel,meta=layout_panel(916,350,p["steps"],p["symbols"] if sym else None,p["diagram_svg"] if diag else None)
        checked_svg(panel)
        assert meta["formula_pt"] in (16,18,20,22,24)
        assert ("符号与物理含义" in panel)==sym
        assert ("物理意义（示意）" in panel)==diag
        assert "data-tex" in panel
        assert "textLength" not in panel

def test_empty_and_overdense_rejected():
    with pytest.raises(ValueError):layout_panel(916,350,[])
    with pytest.raises(ValueError):layout_panel(916,30,fk_example()["steps"])
