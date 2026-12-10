"""Version-neutral opt-in N1.7 inference observer and bounded wire protocol.

No extra model call, backend switch, RNG reset, policy reset or action change.
Only the sampled wire request carries metadata, stripped before model input.
Attention is reconstructed from native Q/K and verified against native context.
Unsupported hooks are missing evidence, not fabricated maps.
"""
from contextlib import ExitStack
from collections.abc import Mapping
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import uuid
from unittest.mock import patch

import numpy as np
from .decision_binding import fingerprint, action_signature

from .native_diagnostic_contract import SCHEMA, CAPABILITY, MAX_SAMPLES, config
TAG = "__memoryvla_native_diagnostics_v1__"
MAX_RECORD = 192 * 1024
MAX_SERVICE_BYTES = 128 * 1024 * 1024
MAX_SERVICE_SAMPLES = 2048
NAME = re.compile(r"[A-Za-z0-9_.-]{1,220}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
IDENTITY = {"job_id","scope","episode","attempt","nonce","tick","checkpoint_sha256","stride","max_samples"}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_name(value):
    if not isinstance(value,str) or not NAME.fullmatch(value) or value in (".",".."):
        raise ValueError("invalid diagnostic identity")
    return value


def check_identity(value):
    if not isinstance(value,dict) or not IDENTITY<=set(value)<=IDENTITY|{"action_sensitivity"}:
        raise ValueError("invalid diagnostic identity")
    for k in ("job_id","scope","episode","nonce"):
        safe_name(value[k])
    if not re.fullmatch(r"[0-9a-f]{32}",value["nonce"]):
        raise ValueError("invalid attempt nonce")
    if not isinstance(value["checkpoint_sha256"],str) or not HEX.fullmatch(value["checkpoint_sha256"]):
        raise ValueError("invalid checkpoint identity")
    c=config({k:value[k] for k in ("stride","max_samples","action_sensitivity") if k in value})
    if (type(value["tick"]) is not int or value["tick"]<0 or value["tick"]%c["stride"]
            or value["tick"]//c["stride"]>=c["max_samples"]
            or type(value["attempt"]) is not int or not 1<=value["attempt"]<=1000):
        raise ValueError("diagnostic sampling budget or attempt mismatch")
    return value


def make_request(observation, identity):
    if TAG in observation:
        raise ValueError("already tagged")
    request=dict(schema=SCHEMA,identity=check_identity(identity),**fingerprint(observation))
    request["request_id"]=sha(encode(request))
    raw=encode(request)
    if len(raw)>16384:raise ValueError("oversized request")
    return {**observation,TAG:np.frombuffer(raw,dtype=np.uint8).copy()},request


def receive(incoming, checkpoint):
    tag=np.asarray(incoming[TAG])
    if tag.dtype!=np.uint8 or tag.ndim!=1 or not 0<len(tag)<=16384:
        raise ValueError("invalid diagnostic tag")
    supplied=json.loads(tag.tobytes())
    obs={k:v for k,v in incoming.items() if k!=TAG}
    _,request=make_request(obs,supplied["identity"])
    if request!=supplied or request["identity"]["checkpoint_sha256"]!=checkpoint:
        raise ValueError("diagnostic request/observation/checkpoint mismatch")
    return obs,request


def relative(request):
    ident=check_identity(request["identity"])
    rid=request["request_id"]
    if not isinstance(rid,str) or not HEX.fullmatch(rid):
        raise ValueError("invalid request digest")
    if sha(encode({k:v for k,v in request.items() if k!="request_id"}))!=rid:
        raise ValueError("request digest mismatch")
    return Path(ident["job_id"])/ident["scope"]/ident["nonce"]/(rid+".json")


def _tensor(value):
    import torch
    if isinstance(value,torch.Tensor):return value
    if isinstance(value,(tuple,list)) and value and isinstance(value[0],torch.Tensor):return value[0]
    x=getattr(value,"last_hidden_state",None)
    return x if isinstance(x,torch.Tensor) else None


def _stats(value):
    import torch
    t=_tensor(value)
    if t is None or not t.numel():return None
    # bounded strided sample, not full activation retention
    x=t.detach().reshape(-1)
    x=x[::max(1,math.ceil(x.numel()/8192))].float()
    if not torch.isfinite(x).all().item():return None
    return dict(shape=list(t.shape),rms=float(x.square().mean().sqrt().item()),
                max_abs=float(x.abs().max().item()),sampled_values=x.numel())


def _selected(sequence, count=3):
    n=len(sequence)
    return sorted({round(i*(n-1)/max(1,count-1)) for i in range(min(n,count))}) if n else []


def _context_probs(q,k,v,out,mask=None,*,scale=None,causal=False,queries=None):
    """Selected actual query rows only; preserve native mask and verify output."""
    import torch
    if any(x.ndim!=4 for x in (q,k,v,out)) or q.shape[0]!=1 or k.shape[0]!=1:
        return None
    if q.shape[1]>64 or k.shape[-2]>8192 or q.shape[1]%k.shape[1] or k.shape[1]!=v.shape[1]:
        return None
    if out.shape!=q.shape or k.shape[-2]!=v.shape[-2] or q.shape[-1]!=k.shape[-1]:
        return None
    idx=queries if queries is not None else list(range(0,q.shape[-2],max(1,math.ceil(q.shape[-2]/8))))[:8]
    if not idx or min(idx)<0 or max(idx)>=q.shape[-2]:return None
    idx=torch.as_tensor(idx,device=q.device,dtype=torch.long)
    # Expand only once, bound allocations before reconstructing.
    factor=q.shape[1]//k.shape[1]
    if k.numel()*factor+v.numel()*factor>16_000_000:return None
    kk=k.detach().repeat_interleave(factor,dim=1) if factor!=1 else k.detach()
    vv=v.detach().repeat_interleave(factor,dim=1) if factor!=1 else v.detach()
    qsel=q.detach().index_select(-2,idx)
    logits=(qsel.float()@kk.float().transpose(-1,-2))*(scale if scale is not None else q.shape[-1]**-.5)
    if causal:
        if q.shape[-2]!=k.shape[-2]:return None
        keep=torch.arange(k.shape[-2],device=q.device)[None,:]<=idx[:,None]
        logits=logits.masked_fill(~keep[None,None],float("-inf"))
    if mask is not None:
        # SDPA permits 2-D Q×K, 3/4-D broadcast masks. Qwen 2-D
        # padding masks are normalized to [B,1,1,K] by the caller.
        if mask.ndim<2 or mask.ndim>4:return None
        if mask.shape[-2]==q.shape[-2]:
            mask=mask.index_select(-2,idx)
        elif mask.shape[-2]!=1:return None
        logits=logits.masked_fill(~mask,float("-inf")) if mask.dtype==torch.bool else logits+mask.float()
    prob=logits.softmax(-1).nan_to_num()
    recon=(prob@vv.float()).to(out.dtype)
    actual=out.detach().index_select(-2,idx)
    err=float((recon.float()-actual.float()).abs().max().item())
    ref=float(actual.float().abs().max().item())
    if not math.isfinite(err) or err>max(.02,.02*ref):return None
    mean=prob.mean(dim=(0,1,2)).detach().cpu().numpy()
    if not np.isfinite(mean).all() or np.any(mean<0):return None
    return dict(weights=mean,context_max_error=err,query_count=len(idx))


class Observer:
    """Scoped read-only hooks on the actual shared N1.7 model."""
    def __init__(self,wrapper):
        self.wrapper=wrapper
        self.layers={}
        self.attention={}
        self.attention_status={}
        self.layout={}
        self.errors=set()
        self.active=None
        self.calls={}
        self.images=None
        self.chunks={}
        self.stack=ExitStack()

    def guard(self,fn):
        def wrapped(*args,**kwargs):
            try:fn(*args,**kwargs)
            except Exception as exc:self.errors.add(type(exc).__name__)
            # Forward hooks never replace native output.
        return wrapped

    def hook(self,module,name):
        if module is None or not hasattr(module,"register_forward_hook"):return
        def record(_m,_args,out):
            if name not in self.layers:
                value=_stats(out)
                if value:self.layers[name]=value
            self.calls[name]=self.calls.get(name,0)+1
        handle=module.register_forward_hook(self.guard(record))
        self.stack.callback(handle.remove)

    def start(self):
        import torch
        import torch.nn.functional as F
        model=self.wrapper.policy.model
        head=model.action_head
        backbone=model.backbone
        qwen=backbone.model
        dit=head.model
        self.model=model

        def backbone_pre(_m,args):
            if self.layout:return
            b=args[0]
            for k in ("input_ids","attention_mask","image_grid_thw"):
                self.layout[k]=b[k].detach().cpu().numpy().copy()
        def backbone_post(_m,args,out):
            self.layout["image_mask"]=out["image_mask"].detach().cpu().numpy().copy()
            self.layout["backbone_attention_mask"]=out["backbone_attention_mask"].detach().cpu().numpy().copy()
            s=_stats(out["backbone_features"])
            if s:self.layers["backbone"]=s
        for h in (backbone.register_forward_pre_hook(self.guard(backbone_pre)),
                  backbone.register_forward_hook(self.guard(backbone_post))):
            self.stack.callback(h.remove)
        # All relevant native layer statistics, but only bounded attention
        # layers and first actual denoising call for each selected layer.
        for i,m in enumerate(qwen.visual.blocks):self.hook(m,"vision.%02d"%i)
        self.hook(qwen.visual.merger,"vision.merger")
        language=qwen.language_model.layers
        for i,m in enumerate(language):self.hook(m,"language.%02d"%i)
        for name in ("vlln","vl_self_attention","state_encoder","action_decoder"):
            self.hook(getattr(head,name,None),name)
        blocks=dit.transformer_blocks
        from .native_visual_geometry import visual_dit_indices
        selected=set(visual_dit_indices(dit,6))
        if not selected:self.errors.add("visual_dit_layer_selection_unavailable")
        for i,m in enumerate(blocks):
            name="dit.%02d"%i
            self.hook(m,name)
            if i not in selected:continue
            def begin(_m,args,kwargs,name=name):
                self.active=name if kwargs.get("encoder_hidden_states") is not None and name not in self.attention else None
            def end(_m,args,out):
                self.active=None
            self.stack.callback(m.attn1.register_forward_pre_hook(self.guard(begin),with_kwargs=True).remove)
            self.stack.callback(m.attn1.register_forward_hook(self.guard(end)).remove)
        old_sdpa=F.scaled_dot_product_attention
        def sdpa(q,k,v,*args,**kwargs):
            out=old_sdpa(q,k,v,*args,**kwargs)
            name=self.active
            if name is not None and name not in self.attention:
                try:
                    dropout=kwargs.get("dropout_p",args[1] if len(args)>1 else 0)
                    causal=kwargs.get("is_causal",args[2] if len(args)>2 else False)
                    if not dropout and not kwargs.get("enable_gqa",False):
                        result=_context_probs(q,k,v,out,kwargs.get("attn_mask",args[0] if args else None),
                            scale=kwargs.get("scale"),causal=causal)
                        if result:self.attention[name]=result
                except Exception as exc:self.errors.add(type(exc).__name__)
            return out
        self.stack.enter_context(patch.object(F,"scaled_dot_product_attention",sdpa))
        text_attn={id(language[i].self_attn):"language.%02d"%i for i in _selected(language,3)}
        first=language[0].self_attn
        namespace=type(first).forward.__globals__
        registry=namespace.get("ALL_ATTENTION_FUNCTIONS")
        backend=getattr(first.config,"_attn_implementation",None)
        self.attention_status["language_backend"]=str(backend)
        for name in text_attn.values():
            self.attention_status[name]="hook_not_called"

        def wrap_dispatch(original):
            def dispatch(module,q,k,v,attention_mask,*args,**kwargs):
                out=original(module,q,k,v,attention_mask,*args,**kwargs)
                name=text_attn.get(id(module))
                if name and name not in self.attention:
                    try:
                        self.attention_status[name]="context_reconstruction_rejected"
                        actual=out[0]
                        # HF attention interfaces return [B,Q,H,D].
                        # Do not guess orientation when the sizes are ambiguous.
                        if actual.shape==(q.shape[0],q.shape[-2],q.shape[1],q.shape[-1]):
                            actual=actual.transpose(1,2)
                        am=self.layout.get("attention_mask")
                        idx=np.flatnonzero(am[0])[-4:].tolist() if am is not None and am.shape[-1]==q.shape[-2] else []
                        if not idx:
                            self.attention_status[name]="query_layout_unavailable"
                            return out
                        mask=attention_mask
                        if mask is not None and mask.ndim==2:mask=mask[:,None,None,:].bool()
                        result=_context_probs(q,k,v,actual,mask,
                            scale=kwargs.get("scaling",getattr(module,"scaling",None)),
                            causal=getattr(module,"is_causal",True),queries=idx)
                        if result:
                            self.attention[name]=result
                            self.attention_status[name]="context_verified"
                    except Exception as exc:
                        self.errors.add(type(exc).__name__)
                        self.attention_status[name]="error:"+type(exc).__name__
                return out
            return dispatch

        # The eager HF route is a module-global function, not a registry
        # entry. Patch only the real existing callable; never switch backend.
        try:
            if backend=="eager" and callable(namespace.get("eager_attention_forward")):
                self.stack.enter_context(patch.dict(namespace,{"eager_attention_forward":wrap_dispatch(namespace["eager_attention_forward"])}))
            elif registry is not None and backend and backend!="eager":
                original=registry[backend]
                registry[backend]=wrap_dispatch(original)
                self.stack.callback(lambda:registry.__setitem__(backend,original))
            else:
                for name in text_attn.values():self.attention_status[name]="backend_hook_unavailable"
        except Exception as exc:
            self.errors.add(type(exc).__name__)
            for name in text_attn.values():self.attention_status[name]="hook_install_error:"+type(exc).__name__
        processor=self.wrapper.policy.processor
        if hasattr(processor,"_apply_vlm_processing"):
            old=processor._apply_vlm_processing
            def process(images,language):
                # Actual processed input, not an invented original-image alignment.
                try:
                    if self.images is None:
                        a=np.asarray(images)
                        if a.ndim==4 and a.shape[0]==3 and a.shape[1]==3 and a.size<=16_000_000:
                            self.images=a.copy()
                except Exception as exc:self.errors.add(type(exc).__name__)
                return old(images,language)
            self.stack.enter_context(patch.object(processor,"_apply_vlm_processing",process))
        old_get=self.wrapper.policy.get_action
        def get_action(*args,**kwargs):
            result=old_get(*args,**kwargs)
            try:
                value=result[0] if isinstance(result,(tuple,list)) else result
                if isinstance(value,Mapping):
                    for key,a in value.items():
                        if len(self.chunks)>=16:break
                        if hasattr(a,"detach"):a=a.detach().float().cpu().numpy()
                        a=np.asarray(a)
                        if a.ndim>=1 and a.size<=32768 and np.isfinite(a).all():
                            self.chunks[str(key)]=dict(shape=list(a.shape),rms=float(np.sqrt(np.mean(a.astype(np.float64)**2))),max_abs=float(np.max(np.abs(a))))
                            # Keep the physical decoded chunk before temporal
                            # ensemble, not only its RMS. Bound total payload.
                            if a.size<=2048 and sum(len(x.get("values",[])) for x in self.chunks.values())+a.size<=4096:
                                self.chunks[str(key)]["values"]=a.reshape(-1).astype(float).tolist()
            except Exception as exc:self.errors.add(type(exc).__name__)
            return result
        self.stack.enter_context(patch.object(self.wrapper.policy,"get_action",get_action))

    def close(self):
        try:self.stack.close()
        except Exception as exc:self.errors.add(type(exc).__name__)

    def finish(self,raw_observation=None):
        result=dict(layers=self.layers,calls=self.calls,decoded_action_groups=self.chunks,
                    attention=[],cameras=[],errors=sorted(self.errors),attention_status=dict(self.attention_status))
        try:
            mask=self.layout["image_mask"][0].astype(bool)
            ids=np.flatnonzero(mask)
            grids=self.layout["image_grid_thw"]
            ip=self.wrapper.policy.processor.processor.image_processor
            merge=int(ip.merge_size)
            keys=self.wrapper.policy.modality_configs["video"].modality_keys
            order=[self.wrapper.robot_obs["observation"][k] for k in keys]
            if len(order)!=3 or np.asarray(grids).shape!=(3,3):return result
            if not getattr(ip,"do_resize",False) or any(getattr(ip,k,False) for k in ("do_center_crop","do_random_crop","do_pad")):
                return result
            if "qwen" not in type(ip).__name__.lower():return result
            cameras=[];offset=0
            for i,(name,grid) in enumerate(zip(order,grids)):
                t,h,w=map(int,grid)
                if t!=1 or min(h,w,merge)<1 or h%merge or w%merge:return result
                rows,cols=h//merge,w//merge
                n=rows*cols
                if n>2048 or offset+n>len(ids):return result
                cam=dict(name=str(name),rows=rows,cols=cols,indices=ids[offset:offset+n])
                offset+=n
                cam["geometry_status"]="raw_or_processed_rgb_unavailable"
                if self.images is not None and raw_observation is not None:
                    try:
                        from .target_mask_capture import array
                        from .native_visual_geometry import exact_uint8_rgb, full_frame_token_geometry, verified_geometry
                        processed=exact_uint8_rgb(self.images[i].transpose(1,2,0))
                        patch_size=getattr(ip,"patch_size",None)
                        cam["geometry_status"]="unsupported_processed_rgb_or_patch_size"
                        if processed is not None and type(patch_size) is int and patch_size>0:
                            token_shape=(h*patch_size,w*patch_size)
                            mapping=full_frame_token_geometry(ip,tuple(processed.shape[:2]),token_shape)
                            cam["geometry_status"]="unsupported_token_resize_geometry"
                            if mapping is not None:
                                cam["token_geometry"]=mapping
                                # The raw mask and RGB must share this exact wire key.
                                cam["geometry_status"]="raw_camera_key_missing"
                                if str(name) in raw_observation:
                                    raw=array(raw_observation[str(name)])
                                    if raw.ndim==4 and raw.shape[0]==1:raw=raw[0]
                                    cam["geometry_status"]="raw_to_processed_rgb_not_verified"
                                    if raw.ndim==3 and raw.shape[-1] in (3,4):
                                        raw=raw[...,:3]
                                        if raw.dtype==np.uint8 and np.array_equal(raw,processed):
                                            cam["wire_key"]=str(name)
                                            cam["raw_grid_aligned"]=True
                                            cam["geometry_status"]="verified_identity"
                                        else:
                                            spec=verified_geometry(getattr(self.wrapper.policy.processor,"eval_image_transform",None),
                                                raw,processed,tuple(processed.shape[:2]))
                                            if spec is not None:
                                                cam["wire_key"]=str(name)
                                                cam["verified_rgb_geometry"]=spec
                                                cam["geometry_status"]="verified_replay"
                    except Exception as exc:
                        cam["geometry_status"]="verification_error:"+type(exc).__name__
                if self.images is not None:
                    try:
                        from PIL import Image
                        im=self.images[i].transpose(1,2,0)
                        if im.dtype==np.float32 and 0<=im.min() and im.max()<=1:im=(im*255).astype(np.uint8)
                        if im.dtype==np.uint8:
                            image=Image.fromarray(im)
                            # Keep full processed pixels where the bounded record allows.
                            for edge,quality in ((256,85),(224,80),(192,75),(144,70)):
                                thumb=image.copy();thumb.thumbnail((edge,edge))
                                stream=io.BytesIO();thumb.save(stream,format="JPEG",quality=quality)
                                if len(stream.getvalue())<=12000:
                                    cam["thumbnail"]=base64.b64encode(stream.getvalue()).decode()
                                    break
                    except Exception:pass
                cameras.append(cam)
            if offset!=len(ids):return result
            result["cameras"]=[{k:v for k,v in c.items() if k!="indices"} for c in cameras]
            for name,row in self.attention.items():
                weights=row["weights"]
                # Only full native token sequence; never map a compressed or
                # unverified key sequence by guessed camera index.
                if len(weights)!=len(mask):
                    result["attention_status"][name]="key_sequence_mapping_mismatch"
                    continue
                maps=[]
                for c in cameras:
                    values=weights[c["indices"]]
                    maps.append(dict(name=c["name"],mass=float(values.sum()),weights=np.round(values,7).tolist()))
                if not any(v["mass"]>1e-8 for v in maps):
                    result["attention_status"][name]="no_visual_mass"
                    continue
                result["attention_status"][name]="published_verified_context"
                result["attention"].append(dict(layer=name,context_max_error=row["context_max_error"],
                    query_count=row["query_count"],maps=maps))
            if not any(r["layer"].startswith("language.") for r in result["attention"]):
                result["errors"].append("language_attention_unavailable")
            if not any(r["layer"].startswith("dit.") for r in result["attention"]):
                result["errors"].append("visual_dit_attention_unavailable")
        except Exception as exc:
            result["errors"].append(type(exc).__name__)
        return result


def install(wrapper,output,checkpoint,budget):
    """Install one connection-local read-only observer; shared service budget."""
    original=wrapper.act
    connection=uuid.uuid4().hex
    seen=set()
    def act(incoming):
        if TAG not in incoming:return original(incoming)
        # Malformed optional metadata never enters the model or retries action.
        obs={k:v for k,v in incoming.items() if k!=TAG}
        try:
            obs,request=receive(incoming,checkpoint)
            rel=relative(request)
            if request["request_id"] in seen or len(seen)>=MAX_SERVICE_SAMPLES:
                raise ValueError("duplicate or connection quota")
            if budget["samples"]>=MAX_SERVICE_SAMPLES or budget["bytes"]>=MAX_SERVICE_BYTES:
                raise ValueError("service quota")
            path=Path(output)/rel
            if path.exists():raise ValueError('capture already exists')
            seen.add(request["request_id"]);budget["samples"]+=1
        except Exception:
            return original(obs)
        sensitivity=None
        if request["identity"].get("action_sensitivity") is True and request["identity"]["tick"]==0 and not budget.get("action_sensitivity_claimed"):
            budget["action_sensitivity_claimed"]=True
            try:
                from .action_sensitivity import probe
                sensitivity=probe(wrapper,obs,original)
            except Exception as exc:
                sensitivity={"schema":"raw-rgb-occlusion-v1","status":"unavailable","reason":type(exc).__name__+": "+str(exc)[:180]}
        observer=Observer(wrapper)
        try:
            observer.start()
        except Exception:
            observer.close()
            return original(obs)
        try:
            action=original(obs)
        finally:
            observer.close()
        try:
            capture=observer.finish(obs)
            if sensitivity is not None:capture["action_sensitivity"]=sensitivity
            record=dict(schema=SCHEMA,request=request,connection=connection,
                        returned_action=action_signature(action),capture=capture)
            raw=encode(record)
            if len(raw)<=MAX_RECORD and budget["bytes"]+len(raw)<=MAX_SERVICE_BYTES:
                path.parent.mkdir(parents=True,exist_ok=True)
                # Atomic publication; old/incomplete records cannot be read.
                temp=path.with_suffix(".pending-"+uuid.uuid4().hex)
                try:
                    with temp.open("xb") as stream:stream.write(raw)
                    import os
                    os.link(temp,path)
                    budget["bytes"]+=len(raw)
                finally:temp.unlink(missing_ok=True)
        except Exception:
            pass
        return action
    wrapper.act=act
