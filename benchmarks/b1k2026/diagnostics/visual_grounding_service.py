"""Bounded V0.0 visual diagnostic on the existing native inference lifecycle.

Only explicitly authorized Train009, Eval017 anchor receipts and seeds are
accepted. A/C/D images are generated server-side. Mask data is stripped before
the unmodified model sees observations. The service is diagnostic-only.
"""
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from .visual_grounding_pair import occlude_pair, paired_forward, save_pair, array
from benchmarks.b1k2026.evaluation.decision_binding import make_tag

MODE="train009-eval017-v001"
STATE_DRIFT_MODE="train009-state-drift-v001"
from .target_shift_service import MODE as TARGET_SHIFT_MODE
from .visual_pathway_v005 import SERVICE_MODE as PATHWAY_MODE
CHECKPOINT="2501efc173ef458104d9e352555049b06f3216d9b4cdd7cd275c9214678ff3a8"
SOURCE_CHECKPOINT="925ffae399e3e129a3485d18ad9b5fe5f3bd58f96fe7a23c3016d3b7851bd1da"
ANCHORS={
"a7edeff6f5b741e5fc6bcbc5805be875110ab6ae6cee55f891463383b1c26f96":0,
"69ec2c87c1f29d2d0e604a0a2d055aa865f0468bd5d53796f5a6af29b77b8038":30,
"161bf542840628143a5eae980cdf9ea6679d368115d2db8da75a0ab4508de8d4":60}
TAG="__visual_grounding_v1__"
MASK="__visual_grounding_target_npz__"
BG="__visual_grounding_background__"
SEEDS=(42,43)

def validate_spec(spec):
    if (spec.get("visual_grounding") not in (MODE, STATE_DRIFT_MODE, TARGET_SHIFT_MODE, PATHWAY_MODE) or spec.get("checkpoint_sha256")!=CHECKPOINT
        or spec.get("version")!="V_0_0" or spec.get("task_name")!="make_microwave_popcorn"
        or spec.get("control_mode")!="temporal_ensemble" or spec.get("rtc") is not False
        or spec.get("language",{}).get("mode")!="task_description"
        or spec.get("session_isolation")!="connection-v1" or (spec.get("gpu_index") not in (0,1,2,3) if spec.get("visual_grounding")==PATHWAY_MODE else spec.get("gpu_index")!=(1 if spec.get("visual_grounding")==TARGET_SHIFT_MODE else 2))
        or spec.get("spatial_diagnostics") or spec.get("residual_diagnostic") is not None
        or spec.get("behavior_seed") is not None):
        raise ValueError("diagnostic requires isolated original Train009 Task40 GPU2 TE/RTC-off service")
    if spec.get("visual_grounding")==PATHWAY_MODE and spec.get("port")!=5590:
        raise ValueError("visual pathway requires dedicated port5590")
    if spec.get("visual_grounding")==TARGET_SHIFT_MODE and spec.get("port")!=5589:
        raise ValueError("target shift requires dedicated GPU1 port5589")
    if spec.get("visual_grounding")==STATE_DRIFT_MODE and spec.get("port")!=5588:
        raise ValueError("state drift mode requires dedicated port 5588")

def _sha(data):
    return hashlib.sha256(data).hexdigest()

def _bytes(a,cap):
    a=array(a)
    if a.ndim!=1 or a.dtype!=np.uint8 or not 0<a.size<=cap:
        raise ValueError("invalid bounded diagnostic metadata")
    return a.tobytes()

def decode(incoming):
    raw=dict(incoming)
    payload=json.loads(_bytes(raw.pop(TAG),65536).decode("utf-8"))
    packed=_bytes(raw.pop(MASK),2*1024*1024)
    receipt=payload["mask_receipt"]
    request=receipt["request"]
    rid=request["request_id"]
    seed=payload["seed"]
    if rid not in ANCHORS or type(seed) is not int or seed not in SEEDS:
        raise ValueError("unknown authorized anchor or seed")
    identity=request["identity"]
    if (identity["job_id"]!="28fe772f8f9d" or identity["source_episode_id"]!=8187
        or identity["checkpoint_sha256"]!=SOURCE_CHECKPOINT or identity["control_tick"]!=ANCHORS[rid]
        or receipt["target"]!="popcorn_bag_73" or _sha(packed)!=receipt["masks_sha256"]):
        raise ValueError("source target-mask receipt mismatch")
    bg={k[len(BG):]:array(raw.pop(k)) for k in list(raw) if k.startswith(BG)}
    rgb={k for k in raw if k.endswith("::rgb")}
    _,verified=make_tag(raw,identity)
    if request!=verified:
        raise ValueError("source wire observation identity changed")
    with np.load(io.BytesIO(packed),allow_pickle=False) as f:
        targets={k:f[k] for k in f.files}
    if set(targets)!=rgb:
        raise ValueError("source mask fields differ")
    if bg:
        if set(bg)!=rgb or payload.get("background_review",{}).get("verified") is not True:
            raise ValueError("background needs independent semantic review")
        # ndarray transport may store booleans as uint8.
        for k,b in bg.items():
            if b.dtype not in (np.dtype("bool"),np.dtype("uint8")) or not np.isin(b,[0,1]).all():
                raise ValueError("background mask is not binary")
        bg={k:b.astype(bool) for k,b in bg.items()}
        c,d,counts=occlude_pair(raw,targets,bg)
        conditions={"A":raw,"C":c,"D":d}
    else:
        # Allow an explicitly partial A/C pair, rather than fabricating D.
        c={k:array(v).copy() for k,v in raw.items()}
        counts={}
        for k in rgb:
            im=c[k][0] if c[k].ndim==4 else c[k]
            t=targets[k]
            if t.dtype!=np.bool_ or t.shape!=im.shape[:2]:
                raise ValueError("target mask alignment failed")
            im[t,:3]=127
            counts[k]=int(t.sum())
        if not sum(counts.values()):
            raise ValueError("target invisible")
        conditions={"A":raw,"C":c}
    return payload,conditions,targets,bg,counts

def install(wrapper,output,seen):
    original=wrapper.act
    def act(incoming):
        import torch
        payload,conditions,targets,bg,counts=decode(incoming)
        rid=payload["mask_receipt"]["request"]["request_id"]
        seed=payload["seed"]
        key=(rid,seed)
        if key in seen or len(seen)>=6:
            raise ValueError("duplicate or excessive visual diagnostic request")
        seen.add(key)
        # Use the original native method, not the transport hook recursively.
        wrapper.act=original
        try:
            rows=paired_forward(wrapper,conditions,seed)
        finally:
            wrapper.act=act
        root=Path(output)/("tick%03d-seed%d"%(ANCHORS[rid],seed))
        result=save_pair(root,dict(protocol=MODE,checkpoint_sha256=CHECKPOINT,
            source_request=payload["mask_receipt"]["request"],seed=seed,
            target_mask_npz_sha256=payload["mask_receipt"]["masks_sha256"],
            background_review=payload.get("background_review"),target_pixels=counts,
            conditions=list(conditions),limitation="frozen input sensitivity, not closed-loop success"),conditions,rows)
        np.savez_compressed(root/"masks.npz",**{"target_"+k:v for k,v in targets.items()},
                            **{"background_"+k:v for k,v in bg.items()})
        return torch.from_numpy(rows["A"]["controller"])
    wrapper.act=act
