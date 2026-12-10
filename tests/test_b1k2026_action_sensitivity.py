import numpy as np
from benchmarks.b1k2026.evaluation.action_sensitivity import patches,validate_result,GROUPS,SCHEMA
from benchmarks.b1k2026.evaluation.native_diagnostic_contract import config
import pytest

def test_equal_area_single_camera_patches():
    obs={f"cam{i}::rgb":np.zeros((1,224,224,3),dtype=np.uint8) for i in range(3)}
    obs["state"]=np.arange(23)
    conditions,cameras=patches(obs)
    assert len(conditions)==28 and len(cameras)==3
    for k,o in conditions.items():
        if k=="A":continue
        changed=[key for key in obs if not np.array_equal(obs[key],o[key])]
        assert len(changed)==1 and changed[0].endswith("::rgb")
        assert np.count_nonzero(o[changed[0]])==74*74*3
    assert all(not v.any() for k,v in obs.items() if k.endswith("::rgb"))
    for c in cameras:
        c.pop("conditions")
        c["groups"]={k:[0.1]*9 for k in GROUPS}
    result=dict(schema=SCHEMA,status="complete",seed=42,prefix=8,forward_calls=29,repeat_floor={k:0. for k in GROUPS},cameras=cameras)
    validate_result(result)
    result["cameras"][0]["groups"]["right_arm"][0]=float("nan")
    with pytest.raises(ValueError):validate_result(result)

def test_opt_in_contract():
    assert config({"stride":60,"max_samples":16})=={"stride":60,"max_samples":16}
    assert config({"stride":60,"max_samples":16,"action_sensitivity":True})["action_sensitivity"]
    with pytest.raises(ValueError):config({"stride":60,"max_samples":16,"action_sensitivity":False})
