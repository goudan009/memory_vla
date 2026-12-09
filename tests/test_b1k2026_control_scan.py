import numpy as np
import pytest
from benchmarks.b1k2026.data.control_scope import ControlScope
from benchmarks.b1k2026.data.control_scan import measure,classify,DEFAULTS,validate_thresholds

@pytest.mark.parametrize("name,dim",[("right_only",8),("left_only",8),("dual_arm",16),("torso_dual",20),("whole_body",23)])
def test_scope(name,dim):
    scope=ControlScope.preset(name)
    assert sum(scope.action_mask)==dim
    assert scope.as_dict()["execution_verified"] is False
    if name=="right_only":
        assert scope.action_mask==(False,)*15+(True,)*8

def sample():
    a=np.zeros((32,23));s=np.zeros((32,61))
    s[:,3:10]=.2;a[:,7:14]=.2
    s[:,53:57]=.5;a[:,3:7]=.5
    s[:,24:26]=.04;a[:,14]=1.
    a[:,15]=np.linspace(0,.2,32);s[:,28]=a[:,15]
    return a,s

def test_right_only_requires_actual_state_and_command():
    a,s=sample()
    scope=ControlScope.preset("right_only")
    assert classify(measure(a,s),scope,DEFAULTS)==[]
    s[-1,3]+=.1
    a[15,3]+=.1
    a[5,0]=.1
    a[-1,14]=-1
    reasons=classify(measure(a,s),scope,DEFAULTS)
    assert set(reasons)=={"base.base_command","torso.joint_command_error",
                         "left.joint_state","left.gripper_command"}

def test_fixed_command_is_not_zero_absolute_joint():
    a,s=sample();a[:,7:14]=0
    assert "left.joint_command_error" in classify(measure(a,s),ControlScope.preset("right_only"),DEFAULTS)

def test_invalid():
    a,s=sample();s[0,0]=np.nan
    with pytest.raises(ValueError): measure(a,s)
    with pytest.raises(ValueError): validate_thresholds(dict(DEFAULTS,base_qvel=float("nan")))
    with pytest.raises(ValueError): ControlScope(("right","right"))
