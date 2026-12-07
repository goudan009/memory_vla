"""Track the spatial parameters actually applied by pinned image augmentation.

Only installed in the isolated geometry overlay. Never resample crop/rotate
parameters or approximate padding from the final shape. Replay uses the
same class methods, so the trace sees each view's actual input/output size.
"""
from contextvars import ContextVar
from functools import wraps
import inspect

import numpy as np

from .kinematic_geometry_inputs import resize_inverse

_TRACE = ContextVar("r1pro_pixel_trace",default=None)
_INSTALLED = set()


def translation(x,y):
    return np.array([[1.,0.,x],[0.,1.,y],[0.,0.,1.]])


class PixelTrace:
    def __init__(self,hw,previous=None):
        self.hw = tuple(hw)
        if previous is None:
            self.original_hw = self.hw
            self.inverse = np.eye(3)
            self.domains = []
        else:
            self.original_hw,inv = previous
            self.original_hw = tuple(self.original_hw)
            self.inverse = np.asarray(inv,dtype=np.float64)
            self.domains = [(self.hw,np.eye(3))]
            if self.inverse.shape != (3,3):
                raise ValueError("bad wrapper pixel map")

    def apply(self,source_hw,output_hw,inverse):
        source_hw,output_hw = tuple(source_hw),tuple(output_hw)
        if source_hw != self.hw:
            raise ValueError(f"untracked spatial transform: {self.hw} -> {source_hw}")
        inv = np.asarray(inverse,dtype=np.float64)
        if inv.shape != (3,3) or not np.isfinite(inv).all():
            raise ValueError("invalid actual pixel transform")
        self.domains = [(hw,a@inv) for hw,a in self.domains]
        self.domains.append((source_hw,inv))
        self.inverse = self.inverse@inv
        self.hw = output_hw

    def finish(self,actual_hw):
        if self.hw != tuple(actual_hw):
            raise ValueError(f"untracked final spatial transform: {self.hw} -> {actual_hw}")
        return self.original_hw,self.hw,self.inverse,tuple(self.domains)


def _wrap(cls,kind):
    if cls in _INSTALLED:
        return
    old = cls.apply
    signature = inspect.signature(old)
    @wraps(old)
    def apply(self,img,*args,**kwargs):
        trace = _TRACE.get()
        if trace is None:
            return old(self,img,*args,**kwargs)
        params = signature.bind(self,img,*args,**kwargs)
        params.apply_defaults()
        p = dict(params.arguments)
        for name,param in signature.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                p.update(p[name])
        before = img.shape[:2]
        out = old(self,img,*args,**kwargs)
        after = out.shape[:2]
        if kind == "pad":
            inv = translation(-p["pad_left"],-p["pad_top"])
            if after != (before[0]+p["pad_top"]+p["pad_bottom"],
                         before[1]+p["pad_left"]+p["pad_right"]):
                raise ValueError("letterbox trace disagrees with output")
        elif kind == "resize":
            inv = resize_inverse(before,after)
        elif kind == "crop":
            x0,y0,x1,y1 = p["crop_coords"]
            # Actual numpy slice semantics in the pinned fractional crops.
            if min(x0,y0) < 0 or x1 <= x0 or y1 <= y0 or after != (
                    min(y1,before[0])-y0,min(x1,before[1])-x0):
                raise ValueError("crop trace disagrees with output")
            inv = translation(x0,y0)
        elif kind == "rotate":
            if getattr(self,"crop_border",False) or before != after:
                raise ValueError("unsupported rotation crop")
            if "matrix" not in p:
                raise ValueError("actual albumentations rotation matrix unavailable")
            m = np.asarray(p["matrix"],dtype=np.float64)
            if m.shape == (2,3):
                m = np.vstack([m,[0,0,1]])
            if m.shape != (3,3):
                raise ValueError("invalid rotation matrix")
            inv = np.linalg.inv(m)
        else:
            raise ValueError("unsupported spatial augmentation")
        trace.apply(before,after,inv)
        return out
    cls.apply = apply
    _INSTALLED.add(cls)


def install(module):
    """Module is the actual pinned image_augmentations module."""
    _wrap(module.LetterBoxPad,"pad")
    _wrap(module.A.SmallestMaxSize,"resize")
    _wrap(module.FractionalRandomCrop,"crop")
    _wrap(module.FractionalCenterCrop,"crop")
    _wrap(module.A.Rotate,"rotate")


def validate_pipeline(transform,module):
    allowed = {module.LetterBoxPad,module.A.SmallestMaxSize,
               module.FractionalRandomCrop,module.FractionalCenterCrop,
               module.A.Rotate,module.A.ColorJitter}
    if any(type(t) not in allowed for t in transform.transforms):
        raise ValueError("unverified augmentation in geometry-enabled pipeline")
    # Albumentations 1.4 caches bound targets when each instance is built.
    # Rebind only the image target after class instrumentation; all other
    # target functions and native transform parameters remain untouched.
    for t in transform.transforms:
        if type(t) in _INSTALLED and hasattr(t, "_key2func"):
            t._key2func["image"] = t.apply
    mask_allowed = {module.BackgroundNoiseTransform,module.MaskedColorTransform}
    if any(type(t) not in mask_allowed for t in (getattr(transform,"mask_transforms",None) or [])):
        raise ValueError("unverified mask transform")


def start_frame(hw,previous=None):
    trace = PixelTrace(hw,previous)
    return trace,_TRACE.set(trace)


def end_frame(token):
    _TRACE.reset(token)
