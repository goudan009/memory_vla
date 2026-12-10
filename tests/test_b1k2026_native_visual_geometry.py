import numpy as np
import pytest
from types import SimpleNamespace
from benchmarks.b1k2026.evaluation.native_visual_geometry import visual_dit_indices, verified_geometry, replay_square, token_coverage


def test_alternate_visual_layers():
    dit=type("AlternateVLDiT",(),{})()
    dit.transformer_blocks=[None]*32
    dit.attend_text_every_n_blocks=2
    chosen=visual_dit_indices(dit)
    assert len(chosen)==6 and all(i%4==2 for i in chosen)
    assert chosen[0]==2 and chosen[-1]==30


def test_geometry_rejects_unverified_pixels():
    cv2=pytest.importorskip("cv2")
    def obj(name,**kw):return type(name,(),{})( ) if not kw else type(name,(),kw)()
    resize=lambda:obj("SmallestMaxSize",p=1.,max_size=256,interpolation=cv2.INTER_AREA)
    tf=SimpleNamespace(transforms=[obj("LetterBoxPad",p=1.),resize(),obj("FractionalCenterCrop",p=1.,crop_fraction=.95),resize()])
    raw=np.random.default_rng(1).integers(0,256,(224,224,3),dtype=np.uint8)
    spec=dict(kind="n17_square_eval_v1",input=224,first_resize=256,crop_xyxy=[6,6,249,249],output=256)
    rgb=replay_square(raw,spec)
    assert verified_geometry(tf,raw,rgb,(256,256))==spec
    changed=rgb.copy();changed[3,4,0]^=1
    assert verified_geometry(tf,raw,changed,(256,256)) is None
    assert verified_geometry(tf,raw,rgb,(224,224)) is None
    mask=np.zeros((224,224),dtype=np.uint8);mask[72:150,72:150]=1
    image,grid=token_coverage(mask,spec,8,8)
    assert image.shape==(256,256) and grid.shape==(64,)
    assert grid.min()==0 and grid.max()==1
    assert grid.mean()==pytest.approx(image.mean())
    assert token_coverage(np.zeros_like(mask),spec,8,8)[1].sum()==0


def test_full_frame_token_resize_and_exact_rgb():
    from benchmarks.b1k2026.evaluation.native_visual_geometry import full_frame_token_geometry, exact_uint8_rgb
    ip=type("Qwen2VLImageProcessorFast",(),{"do_resize":True})()
    assert full_frame_token_geometry(ip,(256,256),(224,224))["token_hw"]==[224,224]
    assert full_frame_token_geometry(ip,(256,256),(0,224)) is None
    ip.do_center_crop=True
    assert full_frame_token_geometry(ip,(256,256),(224,224)) is None
    ip.do_center_crop=False
    ip.do_resize=False
    assert full_frame_token_geometry(ip,(256,256),(224,224)) is None
    assert full_frame_token_geometry(object(),(224,224),(224,224)) is None
    a=np.arange(27,dtype=np.uint8).reshape(3,3,3)
    assert np.array_equal(exact_uint8_rgb(a.astype(np.float32)/255),a)
    assert exact_uint8_rgb(np.full((3,3,3),.123,dtype=np.float32)) is None


def test_geometry_optional_letterbox_on_square_source():
    cv2=pytest.importorskip("cv2")
    def obj(name,**kw):return type(name,(),kw)()
    resize=lambda:obj("SmallestMaxSize",p=1.,max_size=256,interpolation=cv2.INTER_AREA)
    tf=SimpleNamespace(transforms=[resize(),obj("FractionalCenterCrop",p=1.,crop_fraction=.95),resize()])
    raw=np.random.default_rng(4).integers(0,256,(224,224,3),dtype=np.uint8)
    spec=dict(kind="n17_square_eval_v1",input=224,first_resize=256,crop_xyxy=[6,6,249,249],output=256)
    rgb=replay_square(raw,spec)
    assert verified_geometry(tf,raw,rgb,(256,256))==spec
    mask=np.zeros((224,224),dtype=np.uint8);mask[60:140,70:160]=1
    image,grid=token_coverage(mask,spec,8,8)
    assert grid.mean()==pytest.approx(image.mean())
