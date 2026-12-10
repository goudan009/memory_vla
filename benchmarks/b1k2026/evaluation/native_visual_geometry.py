"""Verified diagnostic-only geometry for the deterministic N1.7 eval pipeline.

No model call, random transform, or assumed alignment. Record a geometry
descriptor only when replay reproduces the actual pre-VLM RGB byte for byte.
Unsupported pipelines fail closed. No policy input is modified.
"""
import math
import numpy as np


def visual_dit_indices(dit, limit=6):
    blocks=dit.transformer_blocks
    if type(dit).__name__=="AlternateVLDiT":
        period=getattr(dit,"attend_text_every_n_blocks",None)
        if type(period) is not int or period<1:return []
        candidates=[i for i in range(0,len(blocks),2) if i%(2*period)!=0]
    else:
        interleave=getattr(getattr(dit,"config",None),"interleave_self_attention",False)
        candidates=list(range(0,len(blocks),2 if interleave else 1))
    if not candidates:return []
    count=min(len(candidates),limit)
    return [candidates[round(i*(len(candidates)-1)/max(1,count-1))] for i in range(count)]


def _square(value):
    if type(value) is int and 0<value<=2048:return value
    if isinstance(value,(list,tuple)) and len(value)==1:return _square(value[0])
    return None


def _descriptor_ok(spec):
    if not isinstance(spec,dict) or spec.get("kind")!="n17_square_eval_v1":return False
    a,b,c=spec.get("input"),spec.get("first_resize"),spec.get("output")
    crop=spec.get("crop_xyxy")
    return (all(type(v) is int and 0<v<=2048 for v in (a,b,c)) and
        isinstance(crop,list) and len(crop)==4 and all(type(v) is int for v in crop) and
        0<=crop[0]<crop[2]<=b and 0<=crop[1]<crop[3]<=b and crop[2]-crop[0]==crop[3]-crop[1])


def replay_square(value,spec,*,mask=False):
    import cv2
    if not _descriptor_ok(spec):raise ValueError("unsupported geometry")
    value=np.asarray(value)
    size=spec["input"]
    if value.shape[:2]!=(size,size):raise ValueError("source shape mismatch")
    if mask and value.ndim!=2:raise ValueError("invalid mask")
    if not mask and (value.ndim!=3 or value.shape[2]!=3 or value.dtype!=np.uint8):
        raise ValueError("invalid RGB")
    mode=cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    v=cv2.resize(value,(spec["first_resize"],)*2,interpolation=mode)
    x0,y0,x1,y1=spec["crop_xyxy"]
    return cv2.resize(v[y0:y1,x0:x1],(spec["output"],)*2,interpolation=mode)


def full_frame_token_geometry(processor, processed_hw, token_hw):
    """Qwen image processors resize the complete image before patchification.

    The observed image_grid_thw supplies the actual destination shape. Do
    not infer a crop from an unequal pre-VLM and patchification resolution.
    Restrict to known full-frame Qwen image processor implementations and
    reject configured crop/pad operations. Unknown processors fail closed.
    """
    known={"Qwen2VLImageProcessor","Qwen2VLImageProcessorFast",
           "Qwen2_5_VLImageProcessor","Qwen2_5_VLImageProcessorFast",
           "Qwen3VLImageProcessor","Qwen3VLImageProcessorFast"}
    if type(processor).__name__ not in known:return None
    if any(getattr(processor,k,False) for k in ("do_center_crop","do_random_crop","do_pad")):return None
    if len(processed_hw)!=2 or len(token_hw)!=2:return None
    if any(type(x) is not int or not 0<x<=2048 for x in (*processed_hw,*token_hw)):return None
    if tuple(processed_hw)!=tuple(token_hw) and not getattr(processor,"do_resize",False):return None
    return dict(kind="qwen_full_frame_resize_v1",source_hw=list(processed_hw),token_hw=list(token_hw))


def exact_uint8_rgb(value):
    """Accept integer RGB or an exactly equivalent [0,1] float image."""
    value=np.asarray(value)
    if value.ndim!=3 or value.shape[-1]!=3:return None
    if value.dtype==np.uint8:return value
    if value.dtype.kind!="f" or not np.isfinite(value).all() or value.min()<0 or value.max()>1:return None
    rgb=np.rint(value.astype(np.float64)*255).astype(np.uint8)
    return rgb if np.array_equal(rgb.astype(value.dtype)/255,value) else None


def verified_geometry(transform,raw,processed,token_image_shape):
    """Only the exact known square eval pipeline; compare actual RGB pixels."""
    import cv2
    raw=np.asarray(raw);processed=np.asarray(processed)
    if raw.ndim!=3 or raw.shape[2]!=3 or raw.dtype!=np.uint8 or raw.shape[0]!=raw.shape[1]:return None
    if processed.ndim!=3 or processed.shape[2]!=3 or processed.dtype!=np.uint8:return None
    if tuple(processed.shape[:2])!=tuple(token_image_shape):return None
    ts=getattr(transform,"transforms",None)
    if not isinstance(ts,(list,tuple)):return None
    # A square source is unchanged by optional letterboxing.
    names=[type(x).__name__ for x in ts]
    core=["SmallestMaxSize","FractionalCenterCrop","SmallestMaxSize"]
    if names not in (core,["LetterBoxPad"]+core):return None
    if any(float(getattr(x,"p",0))!=1.0 for x in ts):return None
    first_resize,crop,last_resize=ts[-3:]
    first,last=_square(getattr(first_resize,"max_size",None)),_square(getattr(last_resize,"max_size",None))
    frac=getattr(crop,"crop_fraction",None)
    if not first or not last or not isinstance(frac,(int,float)) or not 0<frac<=1:return None
    if any(getattr(x,"interpolation",None)!=cv2.INTER_AREA for x in (first_resize,last_resize)):return None
    cropped=int(first*frac)
    if cropped<1:return None
    start=(first-cropped)//2
    spec=dict(kind="n17_square_eval_v1",input=raw.shape[0],first_resize=first,
        crop_xyxy=[start,start,start+cropped,start+cropped],output=last)
    if np.array_equal(replay_square(raw,spec),processed):return spec
    return None


def token_coverage(mask,spec,rows,cols):
    if type(rows) is not int or type(cols) is not int or min(rows,cols)<1 or rows*cols>2048:
        raise ValueError("invalid token grid")
    from PIL import Image
    image=replay_square(np.asarray(mask,dtype=np.uint8),spec,mask=True) if spec is not None else np.asarray(mask)
    if image.ndim!=2 or not np.isin(image,[0,1]).all():raise ValueError("invalid binary target")
    # Exact fractional area of each token cell on the processed binary mask.
    if image.shape[0]%rows==0 and image.shape[1]%cols==0:
        grid=image.reshape(rows,image.shape[0]//rows,cols,image.shape[1]//cols).mean(axis=(1,3))
    else:
        grid=np.asarray(Image.fromarray(image.astype(np.float32)).resize((cols,rows),resample=Image.Resampling.BOX))
    return image,grid.reshape(-1)
