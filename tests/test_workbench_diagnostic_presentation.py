"""Synthetic regression fixtures; real archives are tested on the host."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from workbench.artifacts.diagnostic_presentation import render_capture
from workbench.artifacts.episode_diagnostics import _presentation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    cameras=("head","left_wrist","right_wrist")
    names=["left_joint","right_joint","global_node"]
    mapping={k:dict(layout=k,raw=k+"-rgb") for k in cameras}
    layouts=[dict(name=k,rows=2,cols=2,token_indices=list(range(i*4,i*4+4)),
        valid=[True]*4,original_hw=[8,8],augmented_hw=[8,8],
        original_from_augmented=np.eye(3).tolist(),valid_domains=[]) for i,k in enumerate(cameras)]
    weight=np.zeros((1,2,3,12),dtype=np.float32)
    weight[:,:,0,:4]=.25
    weight[:,:,1,8:]=.25
    weight[:,:,2,:]=1/12
    cap=tmp_path/"capture.npz"
    shape=(3,1,5,23)
    np.savez_compressed(cap,metadata_json=np.asarray(json.dumps(dict(schema="b1k2026-spatial-diagnostics-v1",node_names=names,layouts=[layouts]))),
        semantic_weight=weight,fused_weight=weight,flow_delta=np.ones(shape),
        flow_effective_delta=np.zeros(shape),flow_base_velocity=np.ones(shape)*2)
    raw=tmp_path/"raw.npz"
    np.savez_compressed(raw,**{v["raw"]:np.full((1,8,8,4),120,dtype=np.uint8) for v in mapping.values()})
    args=dict(control_tick=0,capture_sha256=sha(cap),raw_sha256=sha(raw),camera_map=mapping,
        query_nodes={"left_arm":["left_joint"],"right_arm":["right_joint"],"global":["global_node"]})
    return cap,raw,args


def test_real_array_renderer_and_api_contract(tmp_path):
    cap,raw,args=fixture(tmp_path)
    out=tmp_path/"out"
    frames,p=render_capture(cap,raw,out,**args)
    assert len(frames)==21
    assert p["queries"]["left_arm"]["fused"]["camera_mass"]["head"]==pytest.approx(1)
    assert p["queries"]["right_arm"]["fused"]["camera_mass"]["right_wrist"]==pytest.approx(1)
    assert p["queries"]["global"]["fused"]["camera_mass"]["left_wrist"]==pytest.approx(1/3)
    assert p["network"]["effective_delta"]["right_arm"]==[0,0,0]
    assert p["network"]["raw_delta"]["right_arm"]==[1,1,1]
    assert p["network"]["native_velocity"]["right_arm"]==[2,2,2]
    assert p["queries"]["global"]["semantic"]["scale_max"]==pytest.approx(.25)
    for frame in frames:
        path=out/frame["file"]
        assert sha(path)==frame["sha256"]
        with Image.open(path) as image:
            assert image.size==(8,8) and image.mode=="RGB"
    assert _presentation({"presentation":[p]},frames,5)[0]==p
    assert _presentation(None,frames,5)==[]
    p["queries"]["right_arm"]["fused"]["images"]["head"]="missing"
    with pytest.raises(ValueError,match="not bound"):
        _presentation({"presentation":[p]},frames,5)


def test_archive_digest_and_explicit_node_names(tmp_path):
    cap,raw,args=fixture(tmp_path)
    with pytest.raises(ValueError,match="digest"):
        render_capture(cap,raw,tmp_path/"out",**dict(args,raw_sha256="wrong"))
    with pytest.raises(ValueError,match="query nodes"):
        render_capture(cap,raw,tmp_path/"out",**dict(args,query_nodes={"global":["invented"]}))
