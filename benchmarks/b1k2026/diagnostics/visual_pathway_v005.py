"""V005: native, read-only representation tracing and real activation patching.

Uses exactly the four v004 rendered observations, no masks in model inputs,
no artificial image occlusion, no training or simulator. Hooks are scoped
to the actual frozen Train009 model, preserving native output decoding.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import numpy as np
from .target_shift_service import NAMES, CHECKPOINT, SNAPSHOT, sha_json, validate_bundle
from .visual_grounding_pair import array, fields, sha, _rng, _restore, _seed, GROUPS, summarize

MODE="visual_pathway_v005"
ROOT=Path("/nvme3/projects/memory_vla")
SOURCE_JOB="20261209-114440-ab3c6655"
SOURCE_RECEIPT="24d5f15ad71bd0f8e1369a3f617bac80092cc05a5fc9974643abc6baf9bd6750"
UPSTREAM=Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")
REV="ace36d935b376fbf25cd56371e23877b95407c40"
WEIGHT=ROOT/"Output/B1k2026/v0/v00/train009/step020000/checkpoint"
PROMPT="In the kitchen, take the popcorn bag from the countertop, put it into the microwave, and heat it until the popcorn is cooked so the cooked popcorn ends up inside the bag."
FILES=("benchmarks/b1k2026/diagnostics/visual_pathway_v005.py",
       "benchmarks/b1k2026/diagnostics/target_shift_service.py",
       "benchmarks/b1k2026/diagnostics/visual_grounding_pair.py",
       "benchmarks/b1k2026/simulation/restore_workbench.py")
PINNED={"scripts/b1k/serve_b1k.py":"6ae5314095339551e83f8785fb3844e89605b361",
        "gr00t/model/gr00t_n1d7/gr00t_n1d7.py":"346b597a4b9a115a9a5b1053621f47f07833da09",
        "gr00t/model/modules/qwen3_backbone.py":"658ea88f0d3cfb07a78aa67f6eba50994936ce58",
        "gr00t/model/modules/dit.py":"4bb9994d3c89a738a830c5af927b1cd24d2854a5",
        "gr00t/eval/eval_b1k_wrapper.py":"f9167c74e2f3dca325d60005abb78bf63f56e351"}
def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def upstream_check():
    if subprocess.check_output(["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip()!=REV:
        raise ValueError("pinned upstream revision changed")
    for name,expected in PINNED.items():
        b=(UPSTREAM/name).read_bytes()
        actual=hashlib.sha1(("blob %d\0"%len(b)).encode()+b).hexdigest()
        if actual!=expected:raise ValueError("pinned upstream file changed: "+name)
def load_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k].copy() for k in f.files}
def inputs(directory):
    receipt=json.loads((directory/"render-receipt.json").read_text())
    if sha_json(receipt)!=SOURCE_RECEIPT:raise ValueError("v004 render receipt changed")
    conditions={n:load_npz(directory/(n+"_input.npz")) for n in NAMES}
    validate_bundle(conditions,receipt)
    mask_metrics={};mask_arrays={}
    for n in NAMES:
        m=receipt["conditions"][n]["mask_receipt"]
        p=directory/"target_mask_sidecars"/(m["request"]["request_id"]+".npz")
        if digest(p)!=m["masks_sha256"]:raise ValueError("v004 mask bytes changed")
        masks=load_npz(p)
        mask_arrays[n]=masks
        mask_metrics[n]={}
        for k,v in masks.items():
            if v.dtype!=np.bool_ or v.ndim!=2:raise ValueError("invalid native mask")
            y,x=np.nonzero(v)
            mask_metrics[n][k]={"pixels":int(len(x)),
                "centroid_xy_px":[float(x.mean()),float(y.mean())] if len(x) else None}
    return conditions,mask_metrics,mask_arrays

def prepare(manager,request):
    if (set(request)!={"kind","mode","gpu","capture_job","seed","attempt","notes"}
        or request["kind"]!="b1k2026_stage_restore" or request["mode"]!=MODE
        or request["capture_job"]!=SOURCE_JOB or type(request["gpu"]) is not int
        or request["gpu"] not in (0,1) or type(request["seed"]) is not int or request["seed"]!=42
        or type(request["attempt"]) is not int or request["attempt"]!=1
        or not isinstance(request["notes"],str) or len(request["notes"])>500):
        raise ValueError("registered v005 request only")
    for p in manager.runs.glob("*/visual-pathway-spec.json"):
        if json.loads(p.read_text()).get("mode")==MODE:
            raise ValueError("v005 already registered; inspect existing result")
    directory=manager._directory(SOURCE_JOB)
    result=json.loads((directory/"target-shift.json").read_text())
    if (json.loads((directory/"state.json").read_text()).get("status")!="complete"
        or result.get("valid") is not True or result.get("forward_calls")!=10
        or result.get("render_receipt_sha256")!=SOURCE_RECEIPT):
        raise ValueError("verified completed v004 required")
    inputs(directory)
    python=UPSTREAM/".venv/bin/python"
    if not python.is_file() or not (WEIGHT/"processor_config.json").is_file():
        raise ValueError("local pinned upstream or exact transferred Train009 checkpoint missing")
    upstream_check()
    from benchmarks.b1k2026.simulation.single_arm_pilot import gpu_available
    gpu,uuid=gpu_available(request["gpu"])
    spec=dict(request,checkpoint_sha256=CHECKPOINT,source_receipt_sha256=SOURCE_RECEIPT,
              source_sha256={p:digest(manager.root/p) for p in FILES},upstream_revision=REV,
              source_directory=str(directory),gpu_uuid=uuid,max_native_calls=12)
    argv=[str(python),"-u","-m","benchmarks.b1k2026.diagnostics.visual_pathway_v005",
          "--spec","{run}/visual-pathway-spec.json","--output","{run}/visual-pathway.json"]
    return dict(config=dict(request,category="research_diagnostic"),
        title="V0.0 · visual pathway v005",gpu=gpu,ready=gpu["free_mb"]>=20000,
        required_free_mb=20000,source_files=list(FILES),
        stages=[dict(name="Native VLM/DiT representation and activation patching",argv=argv,
                     spec=spec,spec_file="visual-pathway-spec.json",report="visual-pathway.json")],
        environment=dict(PYTHONPATH=os.pathsep.join((str(manager.root),str(UPSTREAM),str(manager.root/"src"))),
                         HF_HUB_CACHE="/nvme3/models/.hf-cache/hub",HF_HUB_OFFLINE="1",
                         TRANSFORMERS_OFFLINE="1",GROOT_HF_LOCAL_FIRST="1",GROOT_PATCH_MISTRAL="1"))

def tensor(x):
    import torch
    if isinstance(x,torch.Tensor):return x
    if isinstance(x,(tuple,list)) and x and isinstance(x[0],torch.Tensor):return x[0]
    if hasattr(x,"last_hidden_state") and isinstance(x.last_hidden_state,torch.Tensor):return x.last_hidden_state
    raise ValueError("unexpected native layer output "+type(x).__name__)
def snapshot(x):
    return tensor(x).detach().cpu().clone()
def diff(a,b):
    x=array(a).astype(np.float64);y=array(b).astype(np.float64)
    if x.shape!=y.shape:raise ValueError("shape changed")
    d=x-y
    return dict(rms=float(np.sqrt(np.mean(d*d))),max_abs=float(np.max(np.abs(d))),
                relative_l2=float(np.linalg.norm(d.ravel())/max(np.linalg.norm(x.ravel()),1e-12)))
def capture_forward(wrapper,obs,output,donor=None,intervention=None):
    """Capture real layer outputs, and if requested replace exactly one site.
    Donor activations come only from actual B_plus, never constructed vectors.
    """
    import torch
    model=wrapper.policy.model;head=model.action_head
    qwen=model.backbone.model;dit=head.model
    trace={};layout={};handles=[];noise=[];chunks=[];norm=[];state=[]
    calls={}
    def add(name,value):
        i=calls.get(name,0);calls[name]=i+1
        key="%s@%d"%(name,i)
        if key in trace:raise ValueError("duplicate trace key")
        trace[key]=snapshot(value)
        return i,key
    def hook(name):
        def run(module,args,out):
            i,key=add(name,out)
            if intervention==name and i==0:
                old=tensor(out);new=donor[key].to(device=old.device,dtype=old.dtype)
                if new.shape!=old.shape or not isinstance(out,torch.Tensor):
                    raise ValueError("unsafe residual patch layout")
                return new.clone()
        return run
    def backbone_pre(module,args):
        b=args[0]
        for k in ("input_ids","attention_mask","image_grid_thw"):
            layout[k]=snapshot(b[k])
        # Find exact token spans for the named object using the actual
        # tokenizer and IDs, rather than a guessed text-token index.
        ids=array(layout["input_ids"])[0].tolist()
        tokenizer=wrapper.policy.processor.processor.tokenizer
        target_queries.clear()
        for phrase in (" popcorn bag","popcorn bag"):
            needle=tokenizer.encode(phrase,add_special_tokens=False)
            if not needle:continue
            for start in range(len(ids)-len(needle)+1):
                if ids[start:start+len(needle)]==needle:
                    target_queries.extend(range(start,start+len(needle)))
        target_queries[:]=sorted(set(target_queries))
        layout["target_name_query_indices"]=torch.as_tensor(target_queries,dtype=torch.long)
    def backbone_post(module,args,out):
        for k in ("image_mask","backbone_attention_mask"):layout[k]=snapshot(out[k])
        _,key=add("backbone",out["backbone_features"])
        if intervention not in ("backbone_all","backbone_image","backbone_nonimage"):return
        old=out["backbone_features"];new=donor[key].to(old.device,old.dtype)
        if old.shape!=new.shape:raise ValueError("backbone patch shape mismatch")
        if intervention!="backbone_all":
            m=out["image_mask"]&out["backbone_attention_mask"] if intervention=="backbone_image" else (~out["image_mask"])&out["backbone_attention_mask"]
            new=torch.where(m[...,None],new,old)
        out["backbone_features"]=new.clone()
        return out
    def dit_pre(module,args,kwargs):
        add("dit_input",kwargs["hidden_states"])
        add("dit_context",kwargs["encoder_hidden_states"])
        if "timestep" in kwargs:layout["dit_timestep_%d"%(calls["dit_input"]-1)]=snapshot(kwargs["timestep"])
    def attn_pre(name):
        def run(module,args,kwargs):
            if kwargs.get("encoder_hidden_states") is None:return
            # Record actual cross attention mask used; not an attention map.
            mask=kwargs.get("attention_mask")
            if mask is not None:add(name+"_mask",mask)
        return run
    # Capture the actual attention operation only if PyTorch SDPA exposes it.
    # Flash kernels that do not expose Q/K are deliberately not approximated.
    import torch.nn.functional as F
    old_sdpa=F.scaled_dot_product_attention
    attn_records={}
    active=[None];sdpa_index={}
    def start_attn(name):
        def f(module,args,kwargs):
            active[0]=name if kwargs.get("encoder_hidden_states") is not None else None
        return f
    def end_attn(module,args,out):active[0]=None
    def sdpa(q,k,v,*args,**kwargs):
        out=old_sdpa(q,k,v,*args,**kwargs)
        name=active[0]
        if name is None:return out
        i=sdpa_index.get(name,0);sdpa_index[name]=i+1
        try:
            mask=kwargs.get("attn_mask",args[0] if args else None)
            scale=kwargs.get("scale",None)
            if scale is None:scale=q.shape[-1]**-.5
            if q.ndim!=4 or k.ndim!=4 or q.shape[1]!=k.shape[1] or kwargs.get("is_causal",False) or kwargs.get("enable_gqa",False):
                return out
            logits=(q.float()@k.float().transpose(-1,-2))*scale
            if mask is not None:
                logits=logits.masked_fill(~mask,float("-inf")) if mask.dtype==torch.bool else logits+mask.float()
            prob=logits.softmax(-1).nan_to_num()
            recon=(prob@v.float()).to(out.dtype)
            err=float((recon.float()-out.float()).abs().max().item())
            ref=float(out.float().abs().max().item())
            # Numerical parity with actual kernel, bounded tolerance for BF16.
            key=name+"@"+str(i)
            attn_records[key]={"context_max_error":err,"context_max_abs":ref,
                "valid":err<=max(.02,.02*ref)}
            if attn_records[key]["valid"]:trace["attention."+key]=snapshot(prob)
        except (RuntimeError,ValueError) as e:
            attn_records[name+"@"+str(i)]={"valid":False,"error":str(e)[:200]}
        return out
    # Qwen attention dispatch sees post-RoPE Q/K, unlike raw projection
    # hooks. Record only actual object-name query positions. Keep the same
    # attention backend and verify each recovered context against its output.
    text_attn={}
    registry=None;backend=None;original_attention=None
    target_queries=[]
    def qwen_dispatch(module,q,k,v,attention_mask,*args,**kwargs):
        native=original_attention(module,q,k,v,attention_mask,*args,**kwargs)
        if id(module) not in text_attn or not target_queries:return native
        name=text_attn[id(module)]
        try:
            if q.ndim!=4 or k.ndim!=4 or q.shape[0]!=1 or q.shape[-2]!=k.shape[-2]:
                raise ValueError("unsupported Qwen cached/batched layout")
            if q.shape[1]%k.shape[1]:raise ValueError("unsupported grouped-query layout")
            idx=torch.tensor(target_queries,device=q.device,dtype=torch.long)
            if int(idx.max())>=q.shape[-2]:raise ValueError("query index outside actual sequence")
            keys=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
            vals=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
            scale=kwargs.get("scaling",getattr(module,"scaling",q.shape[-1]**-.5))
            logits=(q[:,:,idx,:].float()@keys.float().transpose(-1,-2))*scale
            if getattr(module,"is_causal",True):
                causal=torch.arange(k.shape[-2],device=q.device)[None,:]<=idx[:,None]
                logits=logits.masked_fill(~causal[None,None],float("-inf"))
            if attention_mask is not None:
                if attention_mask.ndim==2:
                    logits=logits.masked_fill(~attention_mask[:,None,None,:].bool(),float("-inf"))
                elif attention_mask.ndim==4:
                    mm=attention_mask[:,:,idx,:] if attention_mask.shape[-2]>1 else attention_mask
                    logits=logits.masked_fill(~mm,float("-inf")) if mm.dtype==torch.bool else logits+mm.float()
                else:raise ValueError("unsupported Qwen attention mask")
            p=logits.softmax(-1).nan_to_num()
            rec=(p@vals.float()).to(q.dtype)
            actual=native[0]
            if actual.shape==(1,q.shape[-2],q.shape[1],q.shape[-1]):
                actual=actual.transpose(1,2)
            if actual.shape!=q.shape:raise ValueError("unexpected native Qwen attention output")
            actual=actual[:,:,idx,:]
            err=float((rec.float()-actual.float()).abs().max().item())
            ref=float(actual.float().abs().max().item())
            key="qwen."+name
            attn_records[key]={"valid":err<=max(.02,.02*ref),"context_max_error":err,
                "context_max_abs":ref,"query_indices":target_queries[:]}
            if attn_records[key]["valid"]:trace["attention."+key]=snapshot(p)
        except (RuntimeError,ValueError,IndexError,TypeError) as e:
            attn_records["qwen."+name]={"valid":False,"error":str(e)[:240]}
        return native
    old_vlm=wrapper.policy.processor._apply_vlm_processing
    def observe_vlm(images,language):
        if "processed_images" in layout:
            raise ValueError("unexpected multiple VLM image batches")
        layout["processed_images"]=np.asarray(images).copy()
        return old_vlm(images,language)
    old_get=wrapper.policy.get_action;old_decode=wrapper.policy.processor.decode_action
    def get(*a,**kw):
        value=old_get(*a,**kw)
        chunks.append(np.concatenate([array(value[0][k]) for k in GROUPS],axis=-1).copy())
        return value
    def decode(value,embodiment_tag,state=None):
        norm.append(array(value).copy())
        return old_decode(value,embodiment_tag,state)
    def random_capture(fn):
        def f(*a,**kw):
            v=fn(*a,**kw);noise.append(dict(shape=list(v.shape),dtype=str(v.dtype),sha256=sha(array(v))))
            return v
        return f
    rng=_rng()
    try:
        handles.append(model.backbone.register_forward_pre_hook(backbone_pre))
        handles.append(model.backbone.register_forward_hook(backbone_post))
        for i,m in enumerate(qwen.visual.blocks):handles.append(m.register_forward_hook(hook("vision.%02d"%i)))
        handles.append(qwen.visual.merger.register_forward_hook(hook("vision.merger")))
        for i,m in enumerate(qwen.language_model.layers):
            handles.append(m.register_forward_hook(hook("language.%02d"%i)))
            text_attn[id(m.self_attn)]="language.%02d"%i
        # Inspect the native attention implementation's actual dispatch
        # table. If absent (e.g. an eager-only implementation), leave VLM
        # attention explicitly unavailable rather than switch backends.
        first=qwen.language_model.layers[0].self_attn
        registry=type(first).forward.__globals__.get("ALL_ATTENTION_FUNCTIONS")
        backend=getattr(first.config,"_attn_implementation",None)
        if registry is not None and backend and backend!="eager":
            original_attention=registry[backend]
            registry[backend]=qwen_dispatch
        for name in ("vlln","vl_self_attention","state_encoder","action_decoder"):
            handles.append(getattr(head,name).register_forward_hook(hook(name)))
        handles.append(dit.register_forward_pre_hook(dit_pre,with_kwargs=True))
        for i,m in enumerate(dit.transformer_blocks):
            name="dit.%02d"%i
            handles.append(m.register_forward_hook(hook(name)))
            handles.append(m.attn1.register_forward_pre_hook(attn_pre(name),with_kwargs=True))
            handles.append(m.attn1.register_forward_pre_hook(start_attn(name),with_kwargs=True))
            handles.append(m.attn1.register_forward_hook(end_attn))
        wrapper.reset();_seed(42)
        with torch.no_grad(),patch.object(wrapper.policy.processor,"_apply_vlm_processing",side_effect=observe_vlm), \
             patch.object(wrapper.policy,"get_action",side_effect=get), \
             patch.object(wrapper.policy.processor,"decode_action",side_effect=decode), \
             patch.object(torch,"randn",side_effect=random_capture(torch.randn)), \
             patch.object(torch,"randn_like",side_effect=random_capture(torch.randn_like)), \
             patch.object(F,"scaled_dot_product_attention",side_effect=sdpa):
            controller=array(wrapper.act(copy.deepcopy(obs))).copy()
        if len(chunks)!=1 or len(norm)!=1 or not noise or chunks[0].shape!=(1,16,23):
            raise ValueError("actual native forward/decoder boundary mismatch")
        if calls.get("backbone")!=1 or calls.get("dit_input")!=head.num_inference_timesteps:
            raise ValueError("native backbone or denoise count mismatch")
        if not all(np.isfinite(x).all() for x in (chunks[0],norm[0],controller)):
            raise ValueError("nonfinite output")
        # Keep full natural activations; intervention results only need decoded
        # outputs and the actual attention/activation delta summary.
        np.savez_compressed(output/"actions.npz",chunk=chunks[0],normalized=norm[0],controller=controller)
        if intervention is None:
            np.savez_compressed(output/"trace.npz",**{k:array(v) for k,v in trace.items()})
        np.savez_compressed(output/"layout.npz",**{k:array(v) for k,v in layout.items()})
        meta={"noise":noise,"calls":calls,"input":fields(obs),"intervention":intervention,
              "attention_reconstruction":attn_records,
              "module_classes":{"backbone":type(model.backbone).__name__,"vision":type(qwen.visual).__name__,
                                "dit":type(dit).__name__}}
        (output/"receipt.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        return dict(trace=trace,layout=layout,chunk=chunks[0],controller=controller,noise=noise,meta=meta)
    finally:
        if original_attention is not None:registry[backend]=original_attention
        for h in reversed(handles):h.remove()
        _restore(rng);wrapper.reset()

def verified_token_masks(wrapper,obs,masks,layout):
    """Map diagnostic masks through deterministic RGB transform with actual RGB
    parity, then resize-only Qwen merged cells. Coverage is an area estimate.
    """
    import cv2
    import inspect
    proc=wrapper.policy.processor
    ip=proc.processor.image_processor
    if any(getattr(ip,k,False) for k in ("do_center_crop","do_random_crop","do_pad")):
        raise ValueError("unverified image processor crop/pad")
    if not getattr(ip,"do_resize",False) or "qwen" not in type(ip).__name__.lower():
        raise ValueError("expected Qwen resize-only processing")
    transform=proc.eval_image_transform
    if not type(transform).__module__.startswith("albumentations"):
        raise ValueError("actual deterministic mask transform is not Albumentations")
    if getattr(transform,"mask_transforms",None):
        raise ValueError("mask-dependent augmentation would invalidate parity")
    keys=wrapper.policy.modality_configs["video"].modality_keys
    order=[wrapper.robot_obs["observation"][k] for k in keys]
    real=array(layout["processed_images"])
    grid=array(layout["image_grid_thw"])
    image=array(layout["image_mask"])[0].astype(bool)
    ids=np.flatnonzero(image);offset=0;out={}
    if real.ndim!=4 or len(real)!=3 or grid.shape!=(3,3) or real.shape[1]!=3:
        raise ValueError("expected three single-frame VLM images")
    for i,k in enumerate(order):
        rgb=obs[k][0,...,:3]
        if tuple(rgb.shape[:2])!=tuple(wrapper.obs_size):
            raise ValueError("unverified wrapper resize geometry")
        m=masks[k]
        transformed=transform(image=rgb.copy(),mask=m.astype(np.uint8))
        im=np.asarray(transformed["image"])
        if im.dtype==np.float32:im=(im*255).astype(np.uint8)
        if not np.array_equal(im.transpose(2,0,1),real[i]):
            raise ValueError("diagnostic transform RGB differs from actual native VLM image")
        mask=np.asarray(transformed["mask"],dtype=np.float32)
        t,h,w=map(int,grid[i]);merge=int(ip.merge_size)
        if t!=1 or h%merge or w%merge:raise ValueError("unexpected Qwen token geometry")
        rows,cols=h//merge,w//merge
        idx=ids[offset:offset+rows*cols];offset+=rows*cols
        if len(idx)!=rows*cols:raise ValueError("actual image token span mismatch")
        frac=cv2.resize(mask,(cols,rows),interpolation=cv2.INTER_AREA).reshape(-1)
        out[k]={"token_indices":idx.tolist(),"rows":rows,"cols":cols,"target_fraction":frac.tolist()}
    if offset!=len(ids):raise ValueError("unmapped actual image tokens")
    return out,{"processor":type(ip).__name__,"processor_sha256":digest(inspect.getfile(type(ip))),
                "patch_size":int(ip.patch_size),"merge_size":int(ip.merge_size),
                "mapping":"actual deterministic RGB parity then resize-only merged row-major cell area"}

def attention_summary(row,maps,original_maps):
    """Camera mass and within-camera target enrichment per head/query."""
    result={}
    for key,trace in row["trace"].items():
        if not key.startswith("attention."):continue
        a=array(trace).astype(np.float64)
        if a.ndim!=4 or a.shape[0]!=1:continue
        for cam,m in maps.items():
            idx=np.asarray(m["token_indices"],dtype=int)
            if len(idx)==0 or max(idx)>=a.shape[-1]:continue
            frac=np.asarray(m["target_fraction"])
            original=np.asarray(original_maps[cam]["target_fraction"])
            w=np.take(a[0],idx,axis=-1)
            mass=w.sum(-1)
            def enrich(f):
                if float(f.mean())<=0:return None
                numerator=np.sum(w*f,axis=-1)
                v=np.divide(numerator,mass*float(f.mean()),out=np.full_like(mass,np.nan),where=mass>1e-9)
                return [[float(x) if np.isfinite(x) else None for x in line] for line in v]
            result.setdefault(key,{})[cam]={"camera_mass":mass.tolist(),
                "target_enrichment":enrich(frac),"original_region_enrichment":enrich(original)}
    return result

def run(spec,output):
    from workbench.jobs.benchmarks import atomic_json
    import torch
    from benchmarks.b1k2026.contracts import checkpoint_digest
    result=dict(protocol=MODE,valid=False,passed=False,forward_calls=0,source_job=SOURCE_JOB,
                checkpoint_sha256=CHECKPOINT,source_receipt_sha256=SOURCE_RECEIPT,errors=[])
    atomic_json(output,result)
    try:
        if spec["mode"]!=MODE or spec["source_receipt_sha256"]!=SOURCE_RECEIPT or spec["max_native_calls"]!=12:
            raise ValueError("unexpected diagnostic identity")
        for p,h in spec["source_sha256"].items():
            if digest(ROOT/p)!=h:raise ValueError("diagnostic source changed: "+p)
        upstream_check()
        if checkpoint_digest(WEIGHT)!=CHECKPOINT:raise ValueError("actual local checkpoint digest mismatch")
        conditions,result["mask_centroids"],mask_arrays=inputs(Path(spec["source_directory"]))
        sys.path.insert(0,str(UPSTREAM))
        from gr00t.eval.eval_b1k_wrapper import B1KPolicyWrapper,load_modality_config
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from gr00t.data.embodiment_tags import EmbodimentTag
        load_modality_config(str(UPSTREAM/"examples/b1k/r1pro.py"))
        tag=EmbodimentTag.NEW_EMBODIMENT
        policy=Gr00tPolicy(embodiment_tag=tag,model_path=str(WEIGHT),device="cuda:0")
        wrapper=B1KPolicyWrapper(policy=policy,embodiment_tag=tag,
            modality_config=json.loads((UPSTREAM/"examples/b1k/r1pro.json").read_text()),
            text_prompt=PROMPT,control_mode="temporal_ensemble")
        model=policy.model
        if model.training or policy.processor.training or model.action_head.num_inference_timesteps!=4:
            raise ValueError("unexpected model mode or native denoise count")
        result["camera_order"]=[{"view":k,"wire_key":wrapper.robot_obs["observation"][k]} for k in policy.modality_configs["video"].modality_keys]
        rows={}
        def call(name,obs,donor=None,intervention=None):
            if result["forward_calls"]>=12:raise ValueError("forward budget exhausted")
            result["forward_calls"]+=1;atomic_json(output,result)
            directory=output.parent/name;directory.mkdir(exist_ok=False)
            row=capture_forward(wrapper,obs,directory,donor,intervention)
            if rows and row["noise"]!=rows["A"]["noise"]:raise ValueError("paired noise mismatch")
            if rows:
                for k in ("input_ids","attention_mask","image_grid_thw","image_mask","backbone_attention_mask"):
                    if not np.array_equal(array(row["layout"][k]),array(rows["A"]["layout"][k])):
                        raise ValueError("native token layout changed: "+k)
            print("V005_FORWARD "+name+" "+str(result["forward_calls"]),flush=True)
            return row
        for name in ("A","A_repeat","A_render","B_minus","B_plus"):
            rows[name]=call(name,conditions["A" if name=="A_repeat" else name])
        a,b=rows["A"],rows["B_plus"]
        repeat=diff(a["chunk"],rows["A_repeat"]["chunk"])
        if repeat["max_abs"]>1e-6:raise ValueError("repeat floor exceeds tolerance")
        common=set.intersection(*(set(v["trace"]) for v in rows.values()))
        result["representation"]={k:{n:diff(a["trace"][k],rows[n]["trace"][k])
            for n in ("A_repeat","A_render","B_minus","B_plus")} for k in sorted(common)
            if not k.endswith("_mask@0") and array(a["trace"][k]).dtype.kind=="f"}
        # Token-specific differences on the actual image/non-image token split;
        # no raw-pixel->patch assertion without verified preprocessing transform.
        image=array(a["layout"]["image_mask"]).astype(bool)
        result["backbone_token_rms"]={n:np.sqrt(np.mean(
            (array(rows[n]["trace"]["backbone@0"]).astype(np.float32)-
             array(a["trace"]["backbone@0"]).astype(np.float32))**2,axis=-1))[0].tolist()
             for n in ("A_render","B_minus","B_plus")}
        result["image_token_indices"]=np.flatnonzero(image[0]).tolist()
        result["image_grid_thw"]=array(a["layout"]["image_grid_thw"]).tolist()
        result["repeat_floor"]=repeat
        try:
            mapped={}
            for name in NAMES:
                mapped[name],mapping=verified_token_masks(wrapper,conditions[name],mask_arrays[name],rows[name]["layout"])
            result["spatial_mapping"]=mapping
            result["mask_token_layouts"]=mapped
            metrics={n:attention_summary(rows[n],mapped[n],mapped["A"]) for n in NAMES}
            (output.parent/"spatial-attention.json").write_text(json.dumps(metrics,allow_nan=False))
            result["spatial_attention_status"]="available" if any(metrics.values()) else "no verified attention rows"
            result["spatial_attention_layers"]={n:len(v) for n,v in metrics.items()}
        except (ValueError,RuntimeError,AttributeError,TypeError,KeyError) as e:
            result["spatial_attention_status"]="unavailable: "+str(e)[:400]
        result["representation_limit"]="One anchor; token changes are not proof of held-out spatial decodability. VLM name-query and DiT attention maps saved only when actual native Q/K dispatch is observed and reconstructed context matches. No raw-pixel map asserted without verified preprocessing."
        atomic_json(output,result)
        blocks=len(model.action_head.model.transformer_blocks)
        sites=["backbone_all","backbone_image","backbone_nonimage"]+["dit.%02d"%i for i in sorted({0,blocks//3,2*blocks//3,blocks-1})]
        result["causal"]={}
        for site in sites:
            row=call("patch-"+site,conditions["A"],b["trace"],site)
            if site=="backbone_all" and diff(row["chunk"],b["chunk"])["max_abs"]>1e-6:
                raise ValueError("complete feature replacement failed B-equivalence")
            # Group-specific decoded action differences and donor-direction projection.
            report={}
            for group,(lo,hi) in GROUPS.items():
                aa=a["chunk"][:,:8,lo:hi].astype(np.float64);bb=b["chunk"][:,:8,lo:hi].astype(np.float64)
                pp=row["chunk"][:,:8,lo:hi].astype(np.float64)
                gap=bb-aa;delta=pp-aa
                floor=np.sqrt(np.mean((rows["A_render"]["chunk"][:,:8,lo:hi]-aa)**2))
                rms=float(np.sqrt(np.mean(gap*gap)))
                report[group]=dict(donor_gap_rms=rms,render_floor_rms=float(floor),
                    patch_delta_rms=float(np.sqrt(np.mean(delta*delta))),
                    projection=float(np.sum(delta*gap)/np.sum(gap*gap)) if rms>max(float(floor),1e-6) else None,
                    donor_error_rms=float(np.sqrt(np.mean((pp-bb)**2))))
            result["causal"][site]=report
            atomic_json(output,result)
        result.update(valid=True,passed=True,training_steps=0,control_steps=0,
                      limitation="Single position counterfactual; residual patches first denoising call only; no closed-loop or cross-scene inference.")
    except Exception:
        import traceback
        result["errors"].append(traceback.format_exc());print(result["errors"][-1],flush=True)
    atomic_json(output,result)
    return 0 if result["valid"] else 1

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    sys.exit(run(json.loads(a.spec.read_text()),a.output))
